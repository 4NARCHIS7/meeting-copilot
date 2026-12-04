// The WebSocket to the server.
import AgentCore
import Foundation

/// URLSession's WebSocket. It sends no Origin header (the server refuses any connection
/// that has one: that is how it tells a web page from this agent) and adds the agent's
/// X-MC-Client header. Messages are sent in order; a failed send is remembered.
final class Link: @unchecked Sendable {
    private let task: URLSessionWebSocketTask
    private let lock = NSLock()
    private var failure: Error?

    init(server: URL) {
        var request = URLRequest(url: server)
        request.setValue(Wire.clientName, forHTTPHeaderField: Wire.clientHeader)
        request.timeoutInterval = 15
        task = URLSession.shared.webSocketTask(with: request)
        task.maximumMessageSize = 1 << 20
    }

    func open() { task.resume() }

    /// A refused handshake: the server's HTTP status (403, 409), when there was one.
    var refusedStatus: Int? {
        guard let response = task.response as? HTTPURLResponse, response.statusCode != 101 else {
            return nil
        }
        return response.statusCode
    }

    var sendError: Error? { lock.withLock { failure } }

    func send(_ text: String) async throws {
        try await task.send(.string(text))
    }

    /// From the audio queue: not awaited, so a slow network never holds the capture back.
    func send(frame: Data) {
        task.send(.data(frame)) { [weak self] error in
            guard let self, let error else { return }
            self.lock.withLock { if self.failure == nil { self.failure = error } }
        }
    }

    func receive() async throws -> ServerMessage {
        switch try await task.receive() {
        case .string(let text): return ServerMessage.parse(text)
        case .data(let data): return ServerMessage.parse(String(decoding: data, as: UTF8.self))
        @unknown default: return .other("?")
        }
    }

    func close() {
        task.cancel(with: .normalClosure, reason: nil)
    }
}
