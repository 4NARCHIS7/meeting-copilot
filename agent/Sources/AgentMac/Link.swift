// The WebSocket to the server.
import AgentCore
import Foundation

/// URLSession's WebSocket. It sends no Origin header (the server refuses any connection
/// that has one: that is how it tells a web page from this agent) and adds the agent's
/// X-MC-Client header. Messages are sent in order; a failed send is remembered.
public final class Link: @unchecked Sendable {
    public let server: URL
    private let task: URLSessionWebSocketTask
    private let lock = NSLock()
    private var failure: Error?

    public init(server: URL) {
        self.server = server
        var request = URLRequest(url: server)
        request.setValue(Wire.clientName, forHTTPHeaderField: Wire.clientHeader)
        request.timeoutInterval = 15
        task = URLSession.shared.webSocketTask(with: request)
        task.maximumMessageSize = 1 << 20
    }

    public func open() { task.resume() }

    /// A refused handshake: the server's HTTP status (403, 409), when there was one.
    public var refusedStatus: Int? {
        guard let response = task.response as? HTTPURLResponse, response.statusCode != 101 else {
            return nil
        }
        return response.statusCode
    }

    public var sendError: Error? { lock.withLock { failure } }

    /// Why the connection failed, in the user's words.
    public func problem(_ error: Error) -> String {
        if let status = refusedStatus { return "Ошибка: \(Link.describe(status))" }
        return "Нет связи с \(server.absoluteString): \(error.localizedDescription)"
            + " Запущен ли `uv run mc serve`?"
    }

    static func describe(_ status: Int) -> String {
        switch status {
        case 403:
            "сервер отказал (403): агент подключается только к своему компьютеру и только к"
                + " серверу в локальном режиме (в демо-режиме приёма звука нет)"
        case 404: "на сервере нет приёма звонков (404): это демо-режим или старая версия"
        case 409: "сервер уже записывает другой звонок (409): сначала остановите его"
        default: "сервер ответил HTTP \(status)"
        }
    }

    public func send(_ text: String) async throws {
        try await task.send(.string(text))
    }

    /// From the audio queue: not awaited, so a slow network never holds the capture back.
    public func send(frame: Data) {
        task.send(.data(frame)) { [weak self] error in
            guard let self, let error else { return }
            self.lock.withLock { if self.failure == nil { self.failure = error } }
        }
    }

    public func receive() async throws -> ServerMessage {
        switch try await task.receive() {
        case .string(let text): return ServerMessage.parse(text)
        case .data(let data): return ServerMessage.parse(String(decoding: data, as: UTF8.self))
        @unknown default: return .other("?")
        }
    }

    public func close() {
        task.cancel(with: .normalClosure, reason: nil)
    }
}
