import AVFAudio
import CoreML
import Spleeter
import SwiftUI
import Darwin
#if os(iOS)
import UIKit
#endif

enum SeparationStatus {
    case notStarted
    case processing(currentProgress: Int, total: Int, fraction: Float)
    case completed(stems: Stems)
    case error(any Error)
}

enum Stems {
    case stems2(Stems2<NamedURL>)
    case stems4(Stems4<NamedURL>)
    case stems5(Stems5<NamedURL>)

    var values: [NamedURL] {
        switch self {
        case let .stems2(stems2): stems2.values
        case let .stems4(stems4): stems4.values
        case let .stems5(stems5): stems5.values
        }
    }
}

struct NamedURL {
    let name: String
    let url: URL
}

private struct ShareItem: Identifiable {
    let url: URL

    var id: String { url.absoluteString }
}

extension URL {
    static func temporaryDirectory(appending path: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(path)
    }
}

private enum ContentViewError: LocalizedError {
    case missingModel(String)
    case invalidGeneratedAudio(String)

    var errorDescription: String? {
        switch self {
        case let .missingModel(name):
            "Missing bundled model: \(name).mlmodelc"
        case let .invalidGeneratedAudio(message):
            message
        }
    }
}

private enum ComputeUnitMode: String, CaseIterable, Identifiable {
    case automatic
    case all
    case cpuAndGPU
    case cpuOnly

    var id: String { rawValue }

    var title: String {
        switch self {
        case .automatic: "Auto"
        case .all: "All"
        case .cpuAndGPU: "CPU+GPU"
        case .cpuOnly: "CPU"
        }
    }

    var computeUnits: MLComputeUnits? {
        switch self {
        case .automatic: nil
        case .all: .all
        case .cpuAndGPU: .cpuAndGPU
        case .cpuOnly: .cpuOnly
        }
    }

    static var benchmarkCandidates: [MLComputeUnits] {
        [.all, .cpuAndGPU, .cpuOnly]
    }

    static func from(computeUnits: MLComputeUnits) -> Self {
        switch computeUnits {
        case .all: .all
        case .cpuAndGPU: .cpuAndGPU
        case .cpuOnly: .cpuOnly
        case .cpuAndNeuralEngine: .all
        @unknown default: .all
        }
    }
}

private enum TwoStemModelVariant: String, CaseIterable, Identifiable {
    case float32
    case mixed

    var id: String { rawValue }

    var title: String {
        switch self {
        case .float32: "Float32"
        case .mixed: "Mixed"
        }
    }

    var modelResourceName: String {
        switch self {
        case .float32: "Spleeter2ModelFloat32"
        case .mixed: "Spleeter2ModelMixed"
        }
    }

    var modelID: String {
        "2stem-\(rawValue)"
    }
}

struct ContentView: View {
    @State private var status: SeparationStatus = .notStarted
    @State private var originalURL: URL? = ContentView.defaultOriginalURL()
    @State private var isDocumentPickerPresented = false
    @State private var shareItem: ShareItem?
    @AppStorage("computeUnitMode") private var computeUnitModeRawValue = ComputeUnitMode.automatic.rawValue
    @AppStorage("twoStemModelVariant") private var twoStemModelVariantRawValue = TwoStemModelVariant.float32.rawValue

    var body: some View {
        VStack {
            if let originalURL {
                AudioPlayerView(title: "Original", namedURLs: [NamedURL(name: " ", url: originalURL)])
                    .id("original-\(originalURL.absoluteString)")

                computeUnitPicker
                twoStemModelPicker

                switch status {
                case .notStarted:
                    separationButtons(originalURL: originalURL)
                case .error:
                    separationButtons(originalURL: originalURL)
                case let .processing(currentProgress, total, fraction):
                    VStack {
                        ProgressView()
                        Text("\(currentProgress) / \(total) (\(fraction * 100, specifier: "%.0f")%)")
                    }
                case let .completed(stems):
                    AudioPlayerView(
                        title: "Separated",
                        namedURLs: stems.values
                    )
                    .id("separated-\(stems.values.map { $0.url.absoluteString }.joined(separator: "|"))")

                    shareSection(namedURLs: stems.values)
                }

                Button("Select another file...") {
                    isDocumentPickerPresented = true
                }
                .sheet(isPresented: $isDocumentPickerPresented) {
                    DocumentPickerView(contentTypes: [.audio], fileURL: $originalURL)
                }
            } else {
                VStack {
                    if Self.defaultOriginalURL() != nil {
                        Button("Use bundled test audio") {
                            originalURL = Self.defaultOriginalURL()
                            status = .notStarted
                        }
                    }

                    Button("Select file...") {
                        isDocumentPickerPresented = true
                    }
                }
                .sheet(isPresented: $isDocumentPickerPresented) {
                    DocumentPickerView(contentTypes: [.audio], fileURL: $originalURL)
                }
            }
        }
        .sheet(item: $shareItem) { item in
            ShareSheet(activityItems: [item.url])
        }

        Button("Reset") {
            status = .notStarted
            originalURL = nil
        }
    }

    @ViewBuilder
    private func separationButtons(originalURL: URL) -> some View {
        Button("Start 2-stem separation") {
            runSeparation2(from: originalURL)
        }

        Button("Start 4-stem separation") {
            runSeparation4(from: originalURL)
        }

        Button("Start 5-stem separation") {
            runSeparation5(from: originalURL)
        }
    }

    @ViewBuilder
    private var computeUnitPicker: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Backend", selection: $computeUnitModeRawValue) {
                ForEach(ComputeUnitMode.allCases) { mode in
                    Text(mode.title).tag(mode.rawValue)
                }
            }
            .pickerStyle(.segmented)

            Text(computeUnitMode == .automatic
                ? "Auto benchmarks backends on a short clip, caches the most stable choice per device and model, then uses it for full separation."
                : "Manual backend override for diagnostics. Auto is recommended.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 8)
    }

    @ViewBuilder
    private var twoStemModelPicker: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("2-Stem Model", selection: $twoStemModelVariantRawValue) {
                ForEach(TwoStemModelVariant.allCases) { variant in
                    Text(variant.title).tag(variant.rawValue)
                }
            }
            .pickerStyle(.segmented)

            Text(twoStemModelVariant == .float32
                ? "Largest model, highest numerical stability."
                : "Mixed precision model, smaller package with fp32 kept on the most sensitive path.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .padding(.bottom, 8)
    }

    @ViewBuilder
    private func shareSection(namedURLs: [NamedURL]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Share separated files")
                .font(.headline)

            ForEach(namedURLs, id: \.url) { namedURL in
                if #available(iOS 16.0, *) {
                    ShareLink(
                        item: namedURL.url,
                        subject: Text(namedURL.name),
                        message: Text("Separated stem: \(namedURL.name)")
                    ) {
                        Label("Share \(namedURL.name)", systemImage: "square.and.arrow.up")
                    }
                } else {
                    Button {
                        shareItem = ShareItem(url: namedURL.url)
                    } label: {
                        Label("Share \(namedURL.name)", systemImage: "square.and.arrow.up")
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 8)
    }

    nonisolated private static func defaultOriginalURL() -> URL? {
        Bundle.main.url(forResource: "稻香", withExtension: "mp3")
    }

    nonisolated private static func modelURL(named name: String) throws -> URL {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw ContentViewError.missingModel(name)
        }
        return url
    }

    nonisolated private static func analyzeGeneratedAudioFiles(_ namedURLs: [NamedURL]) throws -> Double {
        let seamWindow = defaultSeamWindowLength
        let stableChunkLength = defaultStableChunkLength
        var totalScore = 0.0
        var scoredFileCount = 0

        for namedURL in namedURLs {
            let file = try AVAudioFile(forReading: namedURL.url)
            guard file.length > 0 else {
                throw ContentViewError.invalidGeneratedAudio("\(namedURL.name) output is empty.")
            }

            guard let readFormat = AVAudioFormat(
                standardFormatWithSampleRate: file.processingFormat.sampleRate,
                channels: file.processingFormat.channelCount
            ) else {
                throw ContentViewError.invalidGeneratedAudio("Failed to create a read format for \(namedURL.name).")
            }

            guard let buffer = AVAudioPCMBuffer(
                pcmFormat: readFormat,
                frameCapacity: AVAudioFrameCount(min(file.length, 4096))
            ) else {
                throw ContentViewError.invalidGeneratedAudio("Failed to allocate a buffer for \(namedURL.name).")
            }

            try file.read(into: buffer)

            guard buffer.frameLength > 0 else {
                throw ContentViewError.invalidGeneratedAudio("\(namedURL.name) has no readable frames.")
            }

            guard let channelData = buffer.floatChannelData else {
                throw ContentViewError.invalidGeneratedAudio("\(namedURL.name) could not be decoded as PCM float data.")
            }

            let channelCount = Int(file.processingFormat.channelCount)
            let frameCount = Int(buffer.frameLength)
            let hasInvalidSample = (0 ..< channelCount).contains { channelIndex in
                let samples = UnsafeBufferPointer(start: channelData[channelIndex], count: frameCount)
                return samples.contains { !$0.isFinite }
            }

            if hasInvalidSample {
                print("[Spleeter] Invalid samples detected in \(namedURL.name): url=\(namedURL.url.lastPathComponent) sampleRate=\(file.processingFormat.sampleRate) frames=\(file.length)")
                throw ContentViewError.invalidGeneratedAudio("\(namedURL.name) contains invalid sample values.")
            }

            let samples = try AudioFile(forReading: namedURL.url).readMonauralSamples()
            let seamScore = computeSeamScore(
                samples: samples,
                stableChunkLength: stableChunkLength,
                seamWindow: seamWindow
            )
            totalScore += seamScore
            scoredFileCount += 1

            print("[Spleeter] Validated output \(namedURL.name): url=\(namedURL.url.lastPathComponent) sampleRate=\(file.processingFormat.sampleRate) frames=\(file.length) seamScore=\(seamScore)")
        }

        guard scoredFileCount > 0 else {
            return .greatestFiniteMagnitude
        }

        return totalScore / Double(scoredFileCount)
    }

    nonisolated private static func validateGeneratedAudioFiles(_ namedURLs: [NamedURL]) throws {
        _ = try analyzeGeneratedAudioFiles(namedURLs)
    }

    @MainActor
    private func updateStatus(with progress: Spleeter.Progress) {
        status = .processing(
            currentProgress: progress.current,
            total: progress.total,
            fraction: progress.fraction
        )
    }

    private func runSeparation2(from originalURL: URL) {
        status = .processing(currentProgress: 0, total: 1, fraction: 0)
        let mode = computeUnitMode
        let modelVariant = twoStemModelVariant

        Task.detached(priority: .userInitiated) {
            let urls = Stems2<URL>(
                vocals: .temporaryDirectory(appending: "vocals.wav"),
                accompaniment: .temporaryDirectory(appending: "accompaniment.wav")
            )

            do {
                let computeUnits = try await Self.resolveComputeUnits(
                    mode: mode,
                    modelID: modelVariant.modelID,
                    originalURL: originalURL
                ) { candidate, trialInputURL in
                    let trialURLs = Stems2<URL>(
                        vocals: .temporaryDirectory(appending: "trial-vocals-\(UUID().uuidString).wav"),
                        accompaniment: .temporaryDirectory(appending: "trial-accompaniment-\(UUID().uuidString).wav")
                    )
                    let separator = try AudioSeparator2(
                        modelURL: Self.modelURL(named: modelVariant.modelResourceName),
                        computeUnits: candidate
                    )
                    for try await _ in separator.separate(from: trialInputURL, to: trialURLs) {}
                    return [
                        NamedURL(name: "Vocals", url: trialURLs.vocals),
                        NamedURL(name: "Accompaniment", url: trialURLs.accompaniment),
                    ]
                }
                print("[Spleeter] Starting 2-stem separation with model \(modelVariant.rawValue) backend \(Self.describe(computeUnits: computeUnits)) (\(Self.runtimeContextDescription()))")
                let separator = try AudioSeparator2(
                    modelURL: Self.modelURL(named: modelVariant.modelResourceName),
                    computeUnits: computeUnits
                )
                for try await progress in separator.separate(from: originalURL, to: urls) {
                    await updateStatus(with: progress)
                }
                let stems = Stems2(
                    vocals: NamedURL(name: "Vocals", url: urls.vocals),
                    accompaniment: NamedURL(name: "Accompaniment", url: urls.accompaniment)
                )
                try Self.validateGeneratedAudioFiles(stems.values)
                await MainActor.run {
                    status = .completed(
                        stems: .stems2(stems)
                    )
                }
            } catch {
                print("[Spleeter] 2-stem separation failed:", error.localizedDescription)
                await MainActor.run {
                    status = .error(error)
                }
            }
        }
    }

    private func runSeparation4(from originalURL: URL) {
        status = .processing(currentProgress: 0, total: 1, fraction: 0)
        let mode = computeUnitMode

        Task.detached(priority: .userInitiated) {
            let urls = Stems4<URL>(
                vocals: .temporaryDirectory(appending: "vocals.wav"),
                drums: .temporaryDirectory(appending: "drums.wav"),
                bass: .temporaryDirectory(appending: "bass.wav"),
                other: .temporaryDirectory(appending: "other.wav")
            )

            do {
                let computeUnits = try await Self.resolveComputeUnits(
                    mode: mode,
                    modelID: "Spleeter4Model",
                    originalURL: originalURL
                ) { candidate, trialInputURL in
                    let trialURLs = Stems4<URL>(
                        vocals: .temporaryDirectory(appending: "trial-vocals-\(UUID().uuidString).wav"),
                        drums: .temporaryDirectory(appending: "trial-drums-\(UUID().uuidString).wav"),
                        bass: .temporaryDirectory(appending: "trial-bass-\(UUID().uuidString).wav"),
                        other: .temporaryDirectory(appending: "trial-other-\(UUID().uuidString).wav")
                    )
                    let separator = try AudioSeparator4(
                        modelURL: Self.modelURL(named: "Spleeter4Model"),
                        computeUnits: candidate
                    )
                    for try await _ in separator.separate(from: trialInputURL, to: trialURLs) {}
                    return [
                        NamedURL(name: "Vocals", url: trialURLs.vocals),
                        NamedURL(name: "Drums", url: trialURLs.drums),
                        NamedURL(name: "Bass", url: trialURLs.bass),
                        NamedURL(name: "Other", url: trialURLs.other),
                    ]
                }
                print("[Spleeter] Starting 4-stem separation with backend \(Self.describe(computeUnits: computeUnits)) (\(Self.runtimeContextDescription()))")
                let separator = try AudioSeparator4(
                    modelURL: Self.modelURL(named: "Spleeter4Model"),
                    computeUnits: computeUnits
                )
                for try await progress in separator.separate(from: originalURL, to: urls) {
                    await updateStatus(with: progress)
                }
                let stems = Stems4(
                    vocals: NamedURL(name: "Vocals", url: urls.vocals),
                    drums: NamedURL(name: "Drums", url: urls.drums),
                    bass: NamedURL(name: "Bass", url: urls.bass),
                    other: NamedURL(name: "Other", url: urls.other)
                )
                try Self.validateGeneratedAudioFiles(stems.values)
                await MainActor.run {
                    status = .completed(
                        stems: .stems4(stems)
                    )
                }
            } catch {
                print("[Spleeter] 4-stem separation failed:", error.localizedDescription)
                await MainActor.run {
                    status = .error(error)
                }
            }
        }
    }

    private func runSeparation5(from originalURL: URL) {
        status = .processing(currentProgress: 0, total: 1, fraction: 0)
        let mode = computeUnitMode

        Task.detached(priority: .userInitiated) {
            let urls = Stems5<URL>(
                vocals: .temporaryDirectory(appending: "vocals.wav"),
                piano: .temporaryDirectory(appending: "piano.wav"),
                drums: .temporaryDirectory(appending: "drums.wav"),
                bass: .temporaryDirectory(appending: "bass.wav"),
                other: .temporaryDirectory(appending: "other.wav")
            )

            do {
                let computeUnits = try await Self.resolveComputeUnits(
                    mode: mode,
                    modelID: "Spleeter5Model",
                    originalURL: originalURL
                ) { candidate, trialInputURL in
                    let trialURLs = Stems5<URL>(
                        vocals: .temporaryDirectory(appending: "trial-vocals-\(UUID().uuidString).wav"),
                        piano: .temporaryDirectory(appending: "trial-piano-\(UUID().uuidString).wav"),
                        drums: .temporaryDirectory(appending: "trial-drums-\(UUID().uuidString).wav"),
                        bass: .temporaryDirectory(appending: "trial-bass-\(UUID().uuidString).wav"),
                        other: .temporaryDirectory(appending: "trial-other-\(UUID().uuidString).wav")
                    )
                    let separator = try AudioSeparator5(
                        modelURL: Self.modelURL(named: "Spleeter5Model"),
                        computeUnits: candidate
                    )
                    for try await _ in separator.separate(from: trialInputURL, to: trialURLs) {}
                    return [
                        NamedURL(name: "Vocals", url: trialURLs.vocals),
                        NamedURL(name: "Piano", url: trialURLs.piano),
                        NamedURL(name: "Drums", url: trialURLs.drums),
                        NamedURL(name: "Bass", url: trialURLs.bass),
                        NamedURL(name: "Other", url: trialURLs.other),
                    ]
                }
                print("[Spleeter] Starting 5-stem separation with backend \(Self.describe(computeUnits: computeUnits)) (\(Self.runtimeContextDescription()))")
                let separator = try AudioSeparator5(
                    modelURL: Self.modelURL(named: "Spleeter5Model"),
                    computeUnits: computeUnits
                )
                for try await progress in separator.separate(from: originalURL, to: urls) {
                    await updateStatus(with: progress)
                }
                let stems = Stems5(
                    vocals: NamedURL(name: "Vocals", url: urls.vocals),
                    piano: NamedURL(name: "Piano", url: urls.piano),
                    drums: NamedURL(name: "Drums", url: urls.drums),
                    bass: NamedURL(name: "Bass", url: urls.bass),
                    other: NamedURL(name: "Other", url: urls.other)
                )
                try Self.validateGeneratedAudioFiles(stems.values)
                await MainActor.run {
                    status = .completed(
                        stems: .stems5(stems)
                    )
                }
            } catch {
                print("[Spleeter] 5-stem separation failed:", error.localizedDescription)
                await MainActor.run {
                    status = .error(error)
                }
            }
        }
    }

    private var computeUnitMode: ComputeUnitMode {
        ComputeUnitMode(rawValue: computeUnitModeRawValue) ?? .automatic
    }

    private var twoStemModelVariant: TwoStemModelVariant {
        TwoStemModelVariant(rawValue: twoStemModelVariantRawValue) ?? .float32
    }

    nonisolated private static func resolveComputeUnits(
        mode: ComputeUnitMode,
        modelID: String,
        originalURL: URL,
        evaluator: @escaping (MLComputeUnits, URL) async throws -> [NamedURL]
    ) async throws -> MLComputeUnits {
        if let explicit = mode.computeUnits {
            print("[Spleeter] Manual backend override \(describe(computeUnits: explicit)) (\(runtimeContextDescription()))")
            return explicit
        }

        let cacheKey = automaticBackendCacheKey(for: modelID)
        if let cachedRaw = UserDefaults.standard.string(forKey: cacheKey),
           let cachedMode = ComputeUnitMode(rawValue: cachedRaw),
           let cachedUnits = cachedMode.computeUnits {
            print("[Spleeter] Using cached backend \(cachedMode.title) for \(modelID) (\(runtimeContextDescription()))")
            return cachedUnits
        }

        let trialInputURL = try createTrialInputClip(from: originalURL, modelID: modelID)
        defer { removeItemIfExists(at: trialInputURL) }

        var bestCandidate: (units: MLComputeUnits, score: Double)?

        for candidate in ComputeUnitMode.benchmarkCandidates {
            do {
                let namedURLs = try await evaluator(candidate, trialInputURL)
                defer { removeItems(namedURLs.map(\.url)) }

                let seamScore = try analyzeGeneratedAudioFiles(namedURLs)
                print("[Spleeter] Backend benchmark \(describe(computeUnits: candidate)) score=\(seamScore) model=\(modelID) (\(runtimeContextDescription()))")

                if (bestCandidate == nil) || (seamScore < bestCandidate!.score) {
                    bestCandidate = (candidate, seamScore)
                }
            } catch {
                print("[Spleeter] Backend benchmark failed for \(describe(computeUnits: candidate)) model=\(modelID): \(error.localizedDescription)")
            }
        }

        let selected = bestCandidate?.units ?? .all
        UserDefaults.standard.set(ComputeUnitMode.from(computeUnits: selected).rawValue, forKey: cacheKey)
        print("[Spleeter] Selected backend \(describe(computeUnits: selected)) for \(modelID) (\(runtimeContextDescription()))")
        return selected
    }

    nonisolated private static func createTrialInputClip(from originalURL: URL, modelID: String) throws -> URL {
        let audioFile = try AudioFile(forReading: originalURL)
        let trialFrameCount = min(audioFile.length, Int(audioFile.sampleRate * 12))
        let stereoSamples = try audioFile.readStereoSamples(in: 0 ..< trialFrameCount)
        let trialURL = URL.temporaryDirectory(appending: "\(modelID)-trial-input-\(UUID().uuidString).wav")
        let writer = try AudioFileStreamWriter(
            to: trialURL,
            sampleRate: audioFile.sampleRate,
            channelCount: 2
        )
        try writer.append(samples: [stereoSamples.left, stereoSamples.right])
        return trialURL
    }

    nonisolated private static func computeSeamScore(
        samples: [Float],
        stableChunkLength: Int,
        seamWindow: Int
    ) -> Double {
        guard samples.count > stableChunkLength else {
            return 0
        }

        let seamPositions = Array(stride(from: stableChunkLength, to: samples.count, by: stableChunkLength))
        var scores = [Double]()

        for seam in seamPositions {
            guard seam > seamWindow + 2, seam + seamWindow + 2 < samples.count else {
                continue
            }

            let localRange = (seam - seamWindow - 1) ..< (seam + seamWindow + 1)
            let localSamples = Array(samples[localRange])
            var localDiffs = zip(localSamples.dropFirst(), localSamples).map {
                abs(Double($0 - $1))
            }

            let seamDiffIndex = seamWindow
            guard seamDiffIndex < localDiffs.count else {
                continue
            }

            let seamJump = localDiffs.remove(at: seamDiffIndex)
            let baseline = median(localDiffs)
            let leftEnergy = rms(Array(samples[(seam - seamWindow) ..< seam]))
            let rightEnergy = rms(Array(samples[seam ..< (seam + seamWindow)]))
            let energyMismatch = abs(leftEnergy - rightEnergy) / max(max(leftEnergy, rightEnergy), 1e-6)
            let normalizedJump = seamJump / max(baseline, 1e-6)
            scores.append(normalizedJump + energyMismatch)
        }

        guard !scores.isEmpty else {
            return 0
        }

        return scores.reduce(0, +) / Double(scores.count)
    }

    nonisolated private static var defaultStableChunkLength: Int {
        let clampingLength = 1024 * (216 - 1)
        let boundaryTrimLength = min(clampingLength / 3, 1024 * 24)
        return max(1, clampingLength - boundaryTrimLength * 2)
    }

    nonisolated private static var defaultSeamWindowLength: Int {
        min(8192, defaultStableChunkLength / 8)
    }

    nonisolated private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else {
            return 0
        }

        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) / 2
        }
        return sorted[middle]
    }

    nonisolated private static func rms(_ samples: [Float]) -> Double {
        guard !samples.isEmpty else {
            return 0
        }

        let sumSquares = samples.reduce(0.0) { partial, sample in
            partial + Double(sample * sample)
        }
        return sqrt(sumSquares / Double(samples.count))
    }

    nonisolated private static func automaticBackendCacheKey(for modelID: String) -> String {
        "spleeter.backend.\(modelID).\(deviceIdentifier()).\(operatingSystemIdentifier())"
    }

    nonisolated private static func runtimeContextDescription() -> String {
        "device=\(deviceIdentifier()) os=\(operatingSystemIdentifier())"
    }

    nonisolated private static func operatingSystemIdentifier() -> String {
        let version = ProcessInfo.processInfo.operatingSystemVersion
        return "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    nonisolated private static func deviceIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let mirror = Mirror(reflecting: systemInfo.machine)
        return mirror.children.reduce(into: "") { identifier, element in
            guard let value = element.value as? Int8, value != 0 else {
                return
            }
            identifier.append(Character(UnicodeScalar(UInt8(value))))
        }
    }

    nonisolated private static func describe(computeUnits: MLComputeUnits) -> String {
        switch computeUnits {
        case .all: "all"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuOnly: "cpuOnly"
        case .cpuAndNeuralEngine: "cpuAndNeuralEngine"
        @unknown default: "unknown"
        }
    }

    nonisolated private static func removeItems(_ urls: [URL]) {
        urls.forEach(removeItemIfExists(at:))
    }

    nonisolated private static func removeItemIfExists(at url: URL) {
        try? FileManager.default.removeItem(at: url)
    }
}

#if os(iOS)
private struct ShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
#endif
