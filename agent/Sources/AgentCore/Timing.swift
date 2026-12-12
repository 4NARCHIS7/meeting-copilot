// Small timing helpers: the first of two waits, once-only completion, debounced restarts.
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
