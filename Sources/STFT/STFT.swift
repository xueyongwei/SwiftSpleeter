import Accelerate
import Foundation

/// Errors thrown by STFT during FFT setup or buffer operations.
public enum STFTError: Error, Equatable {
    /// Failed to create the FFT setup object.
    case failedToCreateFFT

    /// The FFT size must be a positive power of two.
    case invalidFFTSize(Int)

    /// The hop length must be positive.
    case invalidHopLength(Int)

    /// The frequency limit must be in the valid FFT output range.
    case invalidFrequencyLimit(Int)

    /// The base address of the input sample buffer is nil.
    case noBaseAddress
}

/// Short-Time Fourier Transform (STFT) utility for converting waveforms to spectrograms and vice versa.
///
/// Supports configurable FFT size, hop length, and frequency bin limits.
/// Uses a Hann window and vDSP for FFT computations.
struct STFT {
    /// Size of the FFT window (must be a power of two).
    let fftSize: Int

    /// Number of samples between adjacent FFT windows.
    let hopLength: Int

    /// Maximum frequency bin index to keep (must be <= Nyquist frequency).
    let frequencyLimit: Int

    /// Window function applied to each frame before FFT.
    let window: [Float]

    private let forwardDFT: vDSP.DiscreteFourierTransform<Float>
    private let inverseDFT: vDSP.DiscreteFourierTransform<Float>

    /// Initializes STFT parameters and prepares the FFT setup.
    ///
    /// - Parameters:
    ///   - fftSize: FFT size, must be a power of two.
    ///   - hopLength: Step size between consecutive frames.
    ///   - frequencyLimit: Number of frequency bins to retain (<= fftSize/2 + 1).
    /// - Throws: `STFTError.failedToCreateFFT` if the FFT object could not be created.
    init(fftSize: Int, hopLength: Int, frequencyLimit: Int) throws {
        guard (fftSize > 0) && (fftSize & (fftSize - 1) == 0) else {
            throw STFTError.invalidFFTSize(fftSize)
        }
        guard hopLength > 0 else {
            throw STFTError.invalidHopLength(hopLength)
        }
        guard frequencyLimit <= fftSize / 2 + 1 else {
            throw STFTError.invalidFrequencyLimit(frequencyLimit)
        }

        self.fftSize = fftSize
        self.hopLength = hopLength
        self.frequencyLimit = frequencyLimit

        window = vDSP
            .window(ofType: Float.self, usingSequence: .hanningNormalized, count: fftSize, isHalfWindow: false)

        do {
            forwardDFT = try vDSP.DiscreteFourierTransform(
                count: fftSize,
                direction: .forward,
                transformType: .complexComplex,
                ofType: Float.self
            )
            inverseDFT = try vDSP.DiscreteFourierTransform(
                count: fftSize,
                direction: .inverse,
                transformType: .complexComplex,
                ofType: Float.self
            )
        } catch {
            throw STFTError.failedToCreateFFT
        }
    }

    /// Performs the forward STFT on a waveform, returning a complex spectrogram.
    ///
    /// - Parameter waveform: The input audio signal samples.
    /// - Returns: A `Spectrogram` containing complex frequency-domain frames.
    /// - Throws: `STFTError.noBaseAddress` if an internal buffer's base address is nil.
    func forward(waveform: [Float]) throws -> Spectrogram {
        let pad = fftSize / 2
        let paddedWaveform = [Float](repeating: 0, count: pad) + waveform + [Float](repeating: 0, count: pad)

        let frameCount = (paddedWaveform.count - fftSize) / hopLength + 1
        var realFrames: [[Float]] = []
        var imagFrames: [[Float]] = []
        realFrames.reserveCapacity(frameCount)
        imagFrames.reserveCapacity(frameCount)

        for i in 0 ..< frameCount {
            let start = i * hopLength
            let frame = Array(paddedWaveform[start ..< start + fftSize])

            // Apply window
            let windowed = vDSP.multiply(frame, window)

            let transformed = forwardDFT.transform(
                real: windowed,
                imaginary: [Float](repeating: 0, count: fftSize)
            )

            realFrames.append(Array(transformed.real.prefix(frequencyLimit)))
            imagFrames.append(Array(transformed.imaginary.prefix(frequencyLimit)))
        }

        return Spectrogram(
            realFrames: realFrames,
            imagFrames: imagFrames
        )
    }

    /// Performs the inverse STFT, reconstructing a time-domain waveform from a spectrogram.
    ///
    /// - Parameter spectrogram: The complex spectrogram to invert.
    /// - Returns: The reconstructed time-domain waveform.
    /// - Throws: `STFTError.noBaseAddress` if an internal buffer's base address is nil.
    func inverse(_ spectrogram: Spectrogram) throws -> [Float] {
        let frameCount = spectrogram.realFrames.count
        let outputLength = hopLength * (frameCount - 1) + fftSize
        var output = [Float](repeating: 0, count: outputLength)
        var windowSum = [Float](repeating: 0, count: outputLength)

        for (i, frame) in spectrogram.frames.enumerated() {
            var real = [Float](repeating: 0, count: fftSize)
            var imag = [Float](repeating: 0, count: fftSize)

            let upperFrequencyLimit = min(frame.real.count, fftSize / 2 + 1)
            for k in 0 ..< upperFrequencyLimit {
                real[k] = frame.real[k]
                imag[k] = frame.imag[k]

                if (k > 0) && (k < fftSize / 2) {
                    real[fftSize - k] = frame.real[k]
                    imag[fftSize - k] = -frame.imag[k]
                }
            }

            let inverse = inverseDFT.transform(real: real, imaginary: imag)

            let scale = Float(1.0 / Float(fftSize))
            let inverseTime = vDSP.multiply(scale, inverse.real)

            // Overlap-add windowed signals
            let windowed = vDSP.multiply(inverseTime, window)

            let start = i * hopLength
            for j in 0 ..< fftSize where start + j < output.count {
                output[start + j] += windowed[j]
                windowSum[start + j] += window[j] * window[j]
            }
        }

        // Window scaling
        for i in 0 ..< output.count where windowSum[i] > 1e-8 {
            output[i] /= windowSum[i]
        }

        // Padding trimming and constant scaling
        let pad = fftSize / 2
        return Array(output[pad ..< output.count - pad])
    }
}
