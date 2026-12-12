import Foundation
import Testing

@testable import AgentCore

@Suite struct TimingTests {
    @Test func onceRunsTheFirstCallOnly() {
        let once = Once()
        var runs = 0
        for _ in 0..<3 { once.run { runs += 1 } }
        #expect(runs == 1)
    }

    /// Ctrl+C must end the call while the other side (the server's "saved") is still
    /// waiting on something that does not listen to cancellation.
    @Test func theFirstToFinishWinsWithoutWaitingForTheOther() async {
        let deaf = Task { try? await Task.sleep(for: .seconds(5)) }  // not cancelled by anyone
        let started = ContinuousClock.now
        let winner = await firstOf(
            {
                try? await Task.sleep(for: .milliseconds(50))
                return "ctrl-c"
            },
            {
                await deaf.value
                return "server"
            })
        #expect(winner == "ctrl-c")
        #expect(ContinuousClock.now - started < .seconds(1))
        deaf.cancel()
    }

    /// AirPods connecting switch the output and the input in a row: one restart, not three.
    @Test func aBurstOfCallsRunsOnlyTheLast() async throws {
        let queue = DispatchQueue(label: "test.debouncer")
        let debouncer = Debouncer(delay: 0.2, queue: queue)
        let ran = Locked<[Int]>([])
        for i in 1...3 { debouncer.call { ran.update { $0.append(i) } } }
        try await Task.sleep(for: .milliseconds(600))
        #expect(ran.value == [3])
        debouncer.call { ran.update { $0.append(4) } }  // a later change runs again
        try await Task.sleep(for: .milliseconds(600))
        #expect(ran.value == [3, 4])
    }
}

final class Locked<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value

    init(_ value: Value) { stored = value }
    var value: Value { lock.withLock { stored } }
    func update(_ change: (inout Value) -> Void) { lock.withLock { change(&stored) } }
}
