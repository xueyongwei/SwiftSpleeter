@testable import Spleeter

import AVFAudio
import Foundation
import Testing

struct AudioIOTests {
    @Test
    func readMonauralSamplesAveragesChannelsForRequestedRange() throws {
        let url = try makeAudioFileURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try writeAudioFile(
            to: url,
            channels: [
                [1, 3, 5, 7],
                [3, 5, 7, 9],
            ]
        )

        let audioFile = try AudioFile(forReading: url)
        let monaural = try audioFile.readMonauralSamples(in: 1 ..< 3)

        #expect(monaural.count == 2)
        #expect(monaural[0] == 4)
        #expect(monaural[1] == 6)
    }

    @Test
    func audioFileWriterRejectsMismatchedChannelCount() throws {
        let url = try makeAudioFileURL()
        defer { try? FileManager.default.removeItem(at: url) }

        let writer = try AudioFileStreamWriter(to: url, sampleRate: 44_100, channelCount: 2)

        #expect(throws: AudioFileWriterStreamError.invalidChannelCount) {
            try writer.append(samples: [[0, 1, 2]])
        }
    }

    @Test
    func writtenAudioCanBeOpenedByAVAudioFile() throws {
        let url = try makeAudioFileURL()
        defer { try? FileManager.default.removeItem(at: url) }

        do {
            let writer = try AudioFileStreamWriter(to: url, sampleRate: 44_100, channelCount: 1)
            try writer.append(samples: [[0, 0.25, -0.25, 0]])
        }

        let file = try AVAudioFile(forReading: url)
        #expect(file.length > 0)
        #expect(file.fileFormat.commonFormat == .pcmFormatInt16)
    }

    private func makeAudioFileURL() throws -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("wav")
    }

    private func writeAudioFile(to url: URL, channels: [[Float]]) throws {
        let format = try #require(
            AVAudioFormat(
                standardFormatWithSampleRate: 44_100,
                channels: AVAudioChannelCount(channels.count)
            )
        )
        let frameCount = channels.first?.count ?? 0
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(frameCount)
            )
        )
        buffer.frameLength = AVAudioFrameCount(frameCount)

        let floatChannelData = try #require(buffer.floatChannelData)
        for (channelIndex, samples) in channels.enumerated() {
            let destination = floatChannelData[channelIndex]
            samples.withUnsafeBufferPointer { pointer in
                destination.update(from: pointer.baseAddress!, count: frameCount)
            }
        }

        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
    }
}
