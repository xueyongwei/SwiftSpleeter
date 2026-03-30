import AVFAudio
import SwiftUI

private enum MixedAudioPlayerError: LocalizedError {
    case noItems
    case failedToConfigureAudioSession
    case failedToStartPlayback(String)

    var errorDescription: String? {
        switch self {
        case .noItems:
            "No audio items are available for playback."
        case .failedToConfigureAudioSession:
            "Failed to configure the audio session for playback."
        case let .failedToStartPlayback(message):
            message
        }
    }
}

private enum PlayerState {
    case player(_ players: [(name: String, player: AVAudioPlayer)])
    case error(any Error)
    case none
}

struct AudioPlayerView: View {
    let title: String
    let namedURLs: [NamedURL]

    @State private var playerState: PlayerState = .none

    @State private var timer = Timer.publish(every: 0.1, on: .main, in: .common).autoconnect()

    @State private var currentTime: TimeInterval = 0
    @State private var isPlaying = false

    var body: some View {
        HStack(alignment: .top) {
            Text(title)
                .lineLimit(1)
                .font(.headline)
                .frame(width: 100)

            VStack(alignment: .leading) {
                HStack {
                    Button {
                        play()
                    } label: {
                        Image(systemName: "play.fill")
                    }
                    .disabled(isPlaying)

                    switch playerState {
                    case let .player(players):
                        Button {
                            isPlaying = false
                            pause(players: players.map(\.player))
                        } label: {
                            Image(systemName: "pause.fill")
                        }
                        .disabled(!isPlaying)

                        Slider(
                            value: Binding(
                                get: { currentTime },
                                set: { seek(players: players.map(\.player), to: $0) }
                            ),
                            in: 0 ... (players.map(\.player.duration).max() ?? 0)
                        )
                    case .error, .none:
                        EmptyView()
                    }
                }

                switch playerState {
                case let .player(players):
                    ForEach(players, id: \.name) { player in
                        AudioChannelView(
                            name: player.name,
                            setVolume: {
                                player.player.setVolume($0, fadeDuration: 0.02)
                            }
                        )
                    }
                case .error:
                    EmptyView()
                case .none:
                    EmptyView()
                }
            }

            Spacer(minLength: 0)
        }
        .padding(8)
        .onReceive(timer) { _ in
            guard case let .player(players) = playerState,
                  let firstPlayer = players.first else {
                return
            }

            currentTime = firstPlayer.player.currentTime
            isPlaying = firstPlayer.player.isPlaying
        }
    }

    private func play() {
        let players: [AVAudioPlayer]
        switch playerState {
        case let .player(existingPlayers):
            players = existingPlayers.map(\.player)
        case .error, .none:
            do {
                try configureAudioSession()
                let namedPlayers = try namedURLs.map {
                    try (name: $0.name, player: AVAudioPlayer(contentsOf: $0.url))
                }
                players = namedPlayers.map(\.player)
                playerState = .player(namedPlayers)
            } catch {
                print("[Spleeter] Failed to prepare audio playback:", error.localizedDescription)
                playerState = .error(error)
                return
            }
        }

        isPlaying = true

        for player in players {
            player.prepareToPlay()
            guard player.play() else {
                let error = MixedAudioPlayerError.failedToStartPlayback(
                    "Failed to play \(player.url?.lastPathComponent ?? "audio file")."
                )
                print("[Spleeter] \(error.localizedDescription)")
                playerState = .error(error)
                isPlaying = false
                return
            }
        }
    }

    private func pause(players: [AVAudioPlayer]) {
        for player in players {
            player.pause()
        }
    }

    private func seek(players: [AVAudioPlayer], to time: TimeInterval) {
        for player in players {
            player.currentTime = time
        }
    }

    private func configureAudioSession() throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .default, options: [])
            try session.setActive(true)
        } catch {
            throw MixedAudioPlayerError.failedToConfigureAudioSession
        }
        #endif
    }
}

struct AudioChannelView: View {
    let name: String
    let setVolume: (Float) -> Void

    @State private var isMuted = false
    @State private var volume: Float = 1

    var body: some View {
        HStack {
            Text(name)
                .frame(width: 100)

            Button {
                isMuted.toggle()
            } label: {
                if isMuted {
                    Image(systemName: "speaker.slash.fill")
                } else {
                    Image(systemName: "speaker.wave.2.fill")
                }
            }

            Slider(
                value: $volume,
                in: 0 ... 1
            )
            .disabled(isMuted)
        }
        .onChange(of: isMuted) { newValue in
            setVolume(newValue ? 0 : volume)
        }
        .onChange(of: volume) { newValue in
            setVolume(newValue)
        }
    }
}
