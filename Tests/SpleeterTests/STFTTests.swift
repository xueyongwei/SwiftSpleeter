@testable import Spleeter

import Foundation
import Testing

struct STFTTests {
    @Test
    func stft() throws {
        // fftSize == hopLength * 4 && signal.count % hopLength == 0
        let signal = [Float](repeating: 0, count: 220_160)
        let stft = try STFT(fftSize: 4096, hopLength: 1024, frequencyLimit: 1024)

        let spectrogram = try stft.forward(waveform: signal)
        let reconstructed = try stft.inverse(spectrogram)

        #expect(spectrogram.realFrames.count == 216)
        #expect(spectrogram.realFrames.map(\.count).max() == 1024)
        #expect(spectrogram.realFrames.map(\.count).min() == 1024)
        #expect(reconstructed.count == signal.count)
    }

    @Test
    func stftReconstructsFiniteLowFrequencySignal() throws {
        let sampleCount = 220_160
        let sampleRate: Float = 44_100
        let frequency: Float = 440
        let signal = (0 ..< sampleCount).map { index in
            sin(2 * .pi * frequency * Float(index) / sampleRate)
        }

        let stft = try STFT(fftSize: 4096, hopLength: 1024, frequencyLimit: 1024)
        let spectrogram = try stft.forward(waveform: signal)
        let reconstructed = try stft.inverse(spectrogram)

        #expect(reconstructed.count == signal.count)
        #expect(reconstructed.allSatisfy { $0.isFinite })

        let meanAbsoluteError = zip(signal, reconstructed)
            .map { abs($0 - $1) }
            .reduce(0, +) / Float(signal.count)
        #expect(meanAbsoluteError < 0.01)
    }
}
