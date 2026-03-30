import CoreML

protocol InternalAudioSeparatorProtocol: AudioSeparatorProtocol {
    associatedtype SpleeterModel: SpleeterModelProtocol
    associatedtype AudioFileStreamWriterStems: StemsProtocol
        where AudioFileStreamWriterStems.Value == AudioFileStreamWriter

    typealias MLMultiArrayStems = SpleeterModel.MLMultiArrayStems

    var model: SpleeterModel { get }
    var fftSize: Int { get }
    var frequencyLimit: Int { get }
    var clampingFrameCount: Int { get }

    init(
        model: SpleeterModel,
        fftSize: Int,
        frequencyLimit: Int,
        clampingFrameCount: Int
    ) throws

    func asyncMapStems(
        _ tensors: MLMultiArrayStems,
        _ transform: (MLMultiArray) async throws -> [Float]
    ) async rethrows -> FloatArrayStems

    func mapStems(
        _ urls: URLStems,
        _ transform: (URL) throws -> AudioFileStreamWriter
    ) rethrows -> AudioFileStreamWriterStems
}

extension InternalAudioSeparatorProtocol {
    var hopLength: Int {
        fftSize / 4
    }

    var clampingLength: Int {
        hopLength * (clampingFrameCount - 1)
    }

    var boundaryTrimLength: Int {
        min(clampingLength / 3, hopLength * 24)
    }

    var stableChunkLength: Int {
        max(1, clampingLength - boundaryTrimLength * 2)
    }

    var contextOverlapLength: Int {
        min(stableChunkLength, boundaryTrimLength * 2)
    }

    // swiftlint:disable:next missing_docs
    public init(
        modelURL: URL,
        fftSize: Int,
        frequencyLimit: Int,
        clampingFrameCount: Int
    ) throws {
        try self.init(
            modelURL: modelURL,
            fftSize: fftSize,
            frequencyLimit: frequencyLimit,
            clampingFrameCount: clampingFrameCount,
            computeUnits: .all
        )
    }

    public init(
        modelURL: URL,
        fftSize: Int,
        frequencyLimit: Int,
        clampingFrameCount: Int,
        computeUnits: MLComputeUnits
    ) throws {
        try self.init(
            model: SpleeterModel(contentsOf: modelURL, computeUnits: computeUnits),
            fftSize: fftSize,
            frequencyLimit: frequencyLimit,
            clampingFrameCount: clampingFrameCount
        )
    }

    // swiftlint:disable:next missing_docs
    public func separate(
        from inputURL: URL,
        to outputURLs: URLStems
    ) -> AsyncThrowingStream<Progress, any Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    let audioFile = try AudioFile(forReading: inputURL)
                    let positions = Array(stride(from: 0, to: audioFile.length, by: stableChunkLength))
                    let stemCount = outputURLs.values.count
                    var accumulated = Array(
                        repeating: [Float](repeating: 0, count: audioFile.length),
                        count: stemCount
                    )
                    var weightSums = [Float](repeating: 0, count: audioFile.length)

                    continuation.yield(Progress(total: positions.count, current: 0))

                    for (index, position) in positions.enumerated() {
                        let stableEnd = min(position + stableChunkLength, audioFile.length)
                        let stableRange = position ..< stableEnd
                        let contextRange = expandedRange(
                            stableRange,
                            trimming: boundaryTrimLength,
                            clampedTo: 0 ..< audioFile.length
                        )

                        let chunk = try audioFile.readStereoSamples(in: contextRange)
                        let output = try await separate(chunk: chunk)
                        let weights = blendingWeights(
                            for: contextRange,
                            totalLength: audioFile.length,
                            overlapLength: contextOverlapLength
                        )

                        for (stemIndex, samples) in output.values.enumerated() {
                            accumulate(
                                samples: samples,
                                into: &accumulated[stemIndex],
                                at: contextRange,
                                weights: weights
                            )
                        }

                        accumulate(weights: weights, into: &weightSums, at: contextRange)
                        continuation.yield(Progress(total: positions.count, current: index + 1))
                    }

                    let normalized = normalize(accumulated, weightSums: weightSums)
                    let fileWriters = try mapStems(outputURLs) {
                        try AudioFileStreamWriter(
                            to: $0,
                            sampleRate: audioFile.sampleRate,
                            channelCount: 1
                        )
                    }

                    for (writer, samples) in zip(fileWriters.values, normalized) {
                        try writer.append(samples: [samples])
                    }

                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    // swiftlint:disable:next missing_docs
    public func separate(
        _ waveform: StereoValues<[Float]>
    ) -> AsyncThrowingStream<(FloatArrayStems?, Progress), any Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    let length = max(waveform.left.count, waveform.right.count)
                    let stride = stride(from: 0, to: length, by: stableChunkLength)

                    continuation.yield((
                        nil,
                        Progress(total: stride.underestimatedCount, current: 0)
                    ))

                    for (index, position) in stride.enumerated() {
                        let stableEnd = min(position + stableChunkLength, length)
                        let stableRange = position ..< stableEnd
                        let contextRange = expandedRange(
                            stableRange,
                            trimming: boundaryTrimLength,
                            clampedTo: 0 ..< length
                        )
                        let chunkLength = contextRange.count
                        let chunk = waveform.mapChannels {
                            $0.subarray(in: contextRange, paddedTo: chunkLength)
                        }

                        let output = try await separate(chunk: chunk)

                        continuation.yield((
                            output,
                            Progress(total: stride.underestimatedCount, current: index + 1)
                        ))
                    }

                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Performs separation on a single chunk of stereo waveform using the pretrained Core ML model.
    ///
    /// - Parameter chunk: A chunk of stereo waveform samples.
    ///
    /// - Returns: Separated stems as monaural waveforms with lengths clamped to the input length.
    ///
    /// - Throws: An error if the model prediction or inverse STFT fails.
    private func separate(
        chunk: StereoValues<[Float]>
    ) async throws -> FloatArrayStems {
        let stft = try STFT(
            fftSize: fftSize,
            hopLength: hopLength,
            frequencyLimit: frequencyLimit
        )

        let spectrograms = try chunk.mapChannels {
            try stft.forward(waveform: $0.paddedOrClamped(to: clampingLength))
        }
        let magnitude = try makeMagnitudeMultiArray(from: spectrograms)
        let masks = try await model.prediction(magnitude: magnitude)

        return try await asyncMapStems(masks) { mask in
            let monauralMasked = try apply(mask: mask, to: spectrograms)
            let monauralMaskedWaveform = try stft.inverse(
                Spectrogram(
                    realFrames: monauralMasked.realFrames,
                    imagFrames: monauralMasked.imagFrames
                )
            )

            let maxLength = max(chunk.left.count, chunk.right.count)
            let clamped = monauralMaskedWaveform.prefix(maxLength)
            return Array(clamped)
        }
    }

    private func expandedRange(
        _ range: Range<Int>,
        trimming trimLength: Int,
        clampedTo bounds: Range<Int>
    ) -> Range<Int> {
        let lowerBound = max(bounds.lowerBound, range.lowerBound - trimLength)
        let upperBound = min(bounds.upperBound, range.upperBound + trimLength)
        return lowerBound ..< upperBound
    }

    private func trim(
        _ samples: [Float],
        stableRange: Range<Int>,
        within contextRange: Range<Int>
    ) -> [Float] {
        let start = stableRange.lowerBound - contextRange.lowerBound
        let end = start + stableRange.count
        return Array(samples[start ..< end])
    }

    private func blendingWeights(
        for contextRange: Range<Int>,
        totalLength: Int,
        overlapLength: Int
    ) -> [Float] {
        let frameCount = contextRange.count
        var weights = [Float](repeating: 1, count: frameCount)

        let sideLimit = max(0, frameCount / 2)
        let leftOverlap = contextRange.lowerBound == 0 ? 0 : min(overlapLength, sideLimit)
        let rightOverlap = contextRange.upperBound == totalLength ? 0 : min(overlapLength, sideLimit)

        if leftOverlap > 0 {
            for index in 0 ..< leftOverlap {
                let progress = Float(index + 1) / Float(leftOverlap + 1)
                weights[index] = 0.5 - 0.5 * cos(.pi * progress)
            }
        }

        if rightOverlap > 0 {
            let start = frameCount - rightOverlap
            for index in 0 ..< rightOverlap {
                let progress = Float(index + 1) / Float(rightOverlap + 1)
                let fadeOut = 0.5 + 0.5 * cos(.pi * progress)
                weights[start + index] = min(
                    weights[start + index],
                    fadeOut
                )
            }
        }

        return weights
    }

    private func accumulate(
        samples: [Float],
        into accumulator: inout [Float],
        at range: Range<Int>,
        weights: [Float]
    ) {
        let usableCount = min(samples.count, min(accumulator.count - range.lowerBound, weights.count))

        guard usableCount > 0 else {
            return
        }

        for offset in 0 ..< usableCount {
            let index = range.lowerBound + offset
            accumulator[index] += samples[offset] * weights[offset]
        }
    }

    private func accumulate(
        weights: [Float],
        into weightSums: inout [Float],
        at range: Range<Int>
    ) {
        let usableCount = min(weights.count, weightSums.count - range.lowerBound)

        guard usableCount > 0 else {
            return
        }

        for offset in 0 ..< usableCount {
            weightSums[range.lowerBound + offset] += weights[offset]
        }
    }

    private func normalize(
        _ accumulated: [[Float]],
        weightSums: [Float]
    ) -> [[Float]] {
        accumulated.map { stem in
            zip(stem, weightSums).map { sample, weight in
                guard weight > 1e-6 else {
                    return 0
                }
                return sample / weight
            }
        }
    }

    private func makeMagnitudeMultiArray(
        from spectrograms: StereoValues<Spectrogram>
    ) throws -> MLMultiArray {
        let frameCount = spectrograms.left.realFrames.count
        let frequencyCount = spectrograms.left.realFrames.first?.count ?? 0
        let magnitude = try MLMultiArray.makeFloat32Array(shape: [2, frequencyCount, frameCount])

        for (channelIndex, spectrogram) in [spectrograms.left, spectrograms.right].enumerated() {
            for timeIndex in 0 ..< frameCount {
                let magnitudes = spectrogram.frames[timeIndex].magnitude
                for frequencyIndex in 0 ..< frequencyCount {
                    try magnitude.setFloatValue(
                        magnitudes[frequencyIndex],
                        at: [channelIndex, frequencyIndex, timeIndex]
                    )
                }
            }
        }

        return magnitude
    }

    private func apply(
        mask: MLMultiArray,
        to spectrograms: StereoValues<Spectrogram>
    ) throws -> Spectrogram {
        let frameCount = spectrograms.left.realFrames.count
        let frequencyCount = spectrograms.left.realFrames.first?.count ?? 0

        guard mask.intShape.count == 4 else {
            throw MLMultiArrayError.unexpectedShape(mask.intShape)
        }

        var realFrames = Array(
            repeating: [Float](repeating: 0, count: frequencyCount),
            count: frameCount
        )
        var imagFrames = Array(
            repeating: [Float](repeating: 0, count: frequencyCount),
            count: frameCount
        )

        for timeIndex in 0 ..< frameCount {
            for frequencyIndex in 0 ..< frequencyCount {
                var realSum: Float = 0
                var imagSum: Float = 0

                for (channelIndex, spectrogram) in [spectrograms.left, spectrograms.right].enumerated() {
                    let maskValue = try mask.floatValue(at: [channelIndex, frequencyIndex, timeIndex, 0])
                    realSum += spectrogram.realFrames[timeIndex][frequencyIndex] * maskValue
                    imagSum += spectrogram.imagFrames[timeIndex][frequencyIndex] * maskValue
                }

                realFrames[timeIndex][frequencyIndex] = realSum / 2
                imagFrames[timeIndex][frequencyIndex] = imagSum / 2
            }
        }

        return Spectrogram(realFrames: realFrames, imagFrames: imagFrames)
    }
}
