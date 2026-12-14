// One call from this Mac, start to end: the handshake, the capture of both channels, a
// restart when the input switches, a watch over what each channel delivers, the end. The
// terminal (`mc-agent`) and the menu bar app run this same call and only show it
// differently: everything it has to say comes out as a ``CallEvent``.
import AgentCore
import Foundation

public final class Call: @unchecked Sendable {
    public let options: Options
    private let onEvent: @Sendable (CallEvent) -> Void
    private let stopping = Latch()
    private let lock = NSLock()
    private let emitting = NSLock()  // one event at a time, in order
    private var capture: Capture?  // under the lock, while recording
    private var since: Date?  // under the lock, while recording
    private var over = false  // under the lock: late events of a finished call are dropped

    /// ``onEvent`` is called on any thread, one event at a time and in order, and must not
    /// call back into the call's ``run()``.
    public init(options: Options, onEvent: @escaping @Sendable (CallEvent) -> Void) {
        self.options = options
        self.onEvent = onEvent
    }

    /// Ends the call properly: the server transcribes the last phrases and saves it. Before
    /// the recording begins, cancels it instead. Any thread, any number of times.
    public func stop() { stopping.release() }

    /// When the recording began: nil before it, and again once the call is ending.
    public var recordingSince: Date? { lock.withLock { since } }

    /// dBFS per channel since the last call, for a level meter; empty when not recording.
    public func levels() -> [Channel: Double?] {
        lock.withLock { capture }?.levels() ?? [:]
    }

    private enum Handshake: Sendable {
        case reply(ServerMessage)
        case failure(Error)
        case cancelled
    }

    /// Runs the call until ``stop()``, Stop on the web, or the capture stopping.
    public func run() async -> CallEnd {
        let link = Link(server: options.server)
        link.open()
        emit(.connecting(server: options.server))
        let start = Wire.start(
            title: options.title, channels: options.channels, summarize: options.summarize)
        let handshake = await firstOf(
            { () -> Handshake in
                do {
                    try await link.send(start)
                    self.emit(.waitingForServer)
                    return .reply(try await link.receive())
                } catch {
                    return .failure(error)
                }
            },
            { () -> Handshake in
                await self.stopping.wait()
                return .cancelled
            })
        switch handshake {
        case .reply(.started(let session, let vad, let stt)):
            emit(.started(session: session, stt: stt, vad: vad))
        case .reply(.error(let message)):
            link.close()
            return finish(.failed("Сервер: \(message)"))
        case .reply:
            link.close()
            return finish(.failed("Сервер ответил не по протоколу"))
        case .failure(let error):
            link.close()
            return finish(.failed(link.problem(error)))
        case .cancelled:
            link.close()  // the server drops a call that has not begun
            return finish(.cancelled)
        }

        // Everything the server says from here on: the "saved" at the end, or an error.
        let replies = AsyncStream<ServerMessage> { continuation in
            Task {
                while true {
                    do {
                        let message = try await link.receive()
                        continuation.yield(message)
                        if case .saved = message { break }
                    } catch {
                        break
                    }
                }
                continuation.finish()
            }
        }

        let capture = Capture(
            onFrame: { channel, samples in
                link.send(frame: Wire.frame(channel, samples))
            },
            onStop: { [weak self] error in
                self?.emit(.captureStopped(error.localizedDescription))
                self?.stop()
            })
        do {
            try await capture.start(system: options.system, microphone: options.microphone)
        } catch {
            link.close()
            return finish(.failed("Не удалось начать захват звука: \(error.localizedDescription)"))
        }
        lock.withLock {
            self.capture = capture
            since = Date()
        }
        emit(.recording(channels: options.channels))

        // A switch of the default input restarts the capture on the new device. macOS sends a
        // few changes in a row (AirPods connecting switch output and input): one restart, a
        // second after the last of them.
        let restarts = Debouncer(delay: 1)
        let inputs = InputWatch { [weak self] in
            guard let self, self.options.microphone else { return }
            restarts.call {
                self.emit(.inputChanged)
                Task {
                    do {
                        try await capture.restart()
                        self.emit(.inputRestarted)
                    } catch {
                        self.emit(.inputRestartFailed(error.localizedDescription))
                    }
                }
            }
        }

        // Every 10 s: a channel that stopped delivering sound is said at once, not found out
        // after the call; and again when it is back.
        let watch = Task { [options] in
            let window = 10
            var channels = ChannelWatch(channels: options.channels, start: capture.health())
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(window))
                if Task.isCancelled { break }
                for report in channels.check(capture.health()) {
                    switch report.change {
                    case .fault(let verdict): self.emit(.fault(report.channel, verdict, seconds: window))
                    case .recovered: self.emit(.recovered(report.channel))
                    }
                }
            }
        }

        // A new microphone format mid-call (Bluetooth switching profile) is worth a line.
        let formats = Task {
            var seen = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                let all = capture.health()[.me]?.formats ?? []
                if all.count > seen {
                    if seen > 0, let last = all.last { self.emit(.micFormatChanged(last)) }
                    seen = all.count
                }
            }
        }

        // Until stop(), the capture stopping, or the server ending the call (Stop on the web).
        let serverEnded = Task { () -> ServerMessage? in
            for await message in replies {
                if case .error(let text) = message { self.emit(.serverError(text)) }
                if case .saved = message { return message }
            }
            return nil
        }
        let early = await firstOf(
            { () -> ServerMessage? in
                await self.stopping.wait()
                return nil
            },
            { await serverEnded.value })
        watch.cancel()
        formats.cancel()
        inputs.stop()
        let health = capture.health()  // before stopping: a stuck stream must not hide it
        var reports: [Channel: String] = [:]
        for channel in options.channels {
            reports[channel] = health[channel]?.report ?? "нет данных"
        }
        lock.withLock { since = nil }
        emit(.ending(byServer: early != nil, reports: reports))
        await capture.stop()
        lock.withLock { self.capture = nil }

        var saved = early
        if saved == nil {
            try? await link.send(Wire.stop)
            saved = await serverEnded.value
        }
        link.close()
        let lost = link.sendError?.localizedDescription
        guard case .saved(let result)? = saved else { return finish(.lost(lostAudio: lost)) }
        return finish(.saved(result, lostAudio: lost))
    }

    private func emit(_ event: CallEvent) {
        emitting.withLock {
            guard !lock.withLock({ over }) else { return }
            onEvent(event)
        }
    }

    private func finish(_ end: CallEnd) -> CallEnd {
        emitting.withLock { lock.withLock { over = true } }
        // Wakes the waits on ``stop()`` that lost their race (a call ended by the server or
        // one that did not start): each holds this call, which would never be freed.
        stopping.release()
        return end
    }
}
