@testable import Spleeter

import Testing

struct STFTValidationTests {
    @Test
    func invalidFFTSizeThrows() throws {
        #expect(throws: STFTError.invalidFFTSize(3)) {
            _ = try STFT(fftSize: 3, hopLength: 1, frequencyLimit: 1)
        }
    }

    @Test
    func invalidHopLengthThrows() throws {
        #expect(throws: STFTError.invalidHopLength(0)) {
            _ = try STFT(fftSize: 4, hopLength: 0, frequencyLimit: 1)
        }
    }

    @Test
    func invalidFrequencyLimitThrows() throws {
        #expect(throws: STFTError.invalidFrequencyLimit(4)) {
            _ = try STFT(fftSize: 4, hopLength: 1, frequencyLimit: 4)
        }
    }
}
