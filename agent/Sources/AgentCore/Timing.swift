// Small timing helpers: the first of two waits, once-only completion, debounced restarts,
// a one-shot latch to wait on.
import Foundation

/// Runs its block the first time only.
public final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false

    public init() {}

    public func run(_ block: () -> Void) {
        let first = lock.withLock { () -> Bool in
            defer { done = true }
            return !done
        }
        if first { block() }
    }
}

/// Opens once and stays open; whoever waits on it goes on when it opens, at once if it is
/// already open. Ends a call: Ctrl+C in the terminal, the button in the menu bar, a capture
/// that stopped.
public final class Latch: @unchecked Sendable {
    private let lock = NSLock()
    private var released = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    public init() {}

    public var isOpen: Bool { lock.withLock { released } }

    public func release() {
        let waiters = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            if released { return [] }
            released = true
            defer { waiting = [] }
            return waiting
        }
        for waiter in waiters { waiter.resume() }
    }

    public func wait() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let already = lock.withLock { () -> Bool in
                if released { return true }
                waiting.append(c)
                return false
            }
            if already { c.resume() }
        }
    }
}

/// Runs only the last of several calls made within ``delay`` seconds of each other, on
/// ``queue`` (the main queue unless told otherwise).
public final class Debouncer: @unchecked Sendable {
    private let delay: Double
    private let queue: DispatchQueue
    private var pending: DispatchWorkItem?  // touched on ``queue`` only

    public init(delay: Double, queue: DispatchQueue = .main) {
        self.delay = delay
        self.queue = queue
    }

    public func call(_ block: @escaping () -> Void) {
        queue.async {
            self.pending?.cancel()
            let item = DispatchWorkItem(block: block)
            self.pending = item
            self.queue.asyncAfter(deadline: .now() + self.delay, execute: item)
        }
    }
}

/// Whichever of the two finishes first; the other is left to finish on its own.
///
/// Not a task group: a group waits for all its children before it returns, and a child that
/// awaits something deaf to cancellation (another task's value, a stuck `stopCapture`) kept
/// the call from ending on Ctrl+C.
public func firstOf<T: Sendable>(
    _ a: @escaping @Sendable () async -> T, _ b: @escaping @Sendable () async -> T
) async -> T {
    await withCheckedContinuation { (done: CheckedContinuation<T, Never>) in
        let once = Once()
        Task {
            let value = await a()
            once.run { done.resume(returning: value) }
        }
        Task {
            let value = await b()
            once.run { done.resume(returning: value) }
        }
    }
}
