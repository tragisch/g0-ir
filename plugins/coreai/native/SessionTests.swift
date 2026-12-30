import Foundation
import CoreAI
import CoreAIRuntimeSession

@main
struct SessionTests {
    static func main() async throws {
        if CommandLine.arguments.count == 3 {
            try await dynamic(model: CommandLine.arguments[1], signature: CommandLine.arguments[2])
            return
        }
        guard CommandLine.arguments.count == 2 else { fatalError("expected execution MLP model") }
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let session = try await PreparedSession(modelURL: url, entrypoint: "execution_mlp", policy: .cpu)
        let second = try await PreparedSession(modelURL: url, entrypoint: "execution_mlp", policy: .cpu)
        let x = try Tensor(shape: [1, 2], values: .float32([1, 2]))
        let zero = try Tensor(shape: [1, 2], values: .float32([0, 0]))
        let wrong = try Tensor(shape: [2, 1], values: .float32([1, 2]))
        let first = try await session.execute(["input": x])
        check(first, expected: [0.8859476, 0.1140524])
        // Bias = (0.1, -0.2), then ReLU and Softmax for zero input.
        let zeroExpected: [Float] = [0.5249792, 0.4750208]
        check(try await second.execute(["input": zero]), expected: zeroExpected)
        do {
            _ = try await session.execute(["input": wrong])
            fatalError("invalid input accepted")
        } catch SessionError.invalid { }
        let beforeFailure = await session.resources
        do {
            // The session has accepted and written a valid input. Invoke the
            // real prepared Core AI function with a deliberately missing port
            // to exercise a runtime-thrown error, rather than a mock error.
            _ = try await session.execute(["input": zero]) { function, _ in
                try await function.run(inputs: [:])
            }
            fatalError("Core AI accepted a missing input")
        } catch {
            let message = String(describing: error)
            precondition(message.contains("Missing value") && message.contains("input"), message)
            print("Core AI execution error: \(error)")
        }
        let afterFailure = await session.resources
        precondition(afterFailure == beforeFailure)
        // The rejected invocation wrote zero, so a valid nonzero retry also
        // detects stale input contents. Retain the prior result and check an
        // independent session later in this test.
        check(try await session.execute(["input": x]), expected: [0.8859476, 0.1140524])
        let afterRetry = await session.resources
        precondition(afterRetry.preparations == beforeFailure.preparations)
        precondition(afterRetry.inputAllocations == beforeFailure.inputAllocations)
        precondition(afterRetry.ownedInputBytes == beforeFailure.ownedInputBytes)
        precondition(afterRetry.successfulCalls == beforeFailure.successfulCalls + 1)
        print("Core AI runtime failure and retry on the same prepared session: passed")
        for index in 0..<1000 {
            let useZero = index.isMultiple(of: 2)
            check(try await session.execute(["input": useZero ? zero : x]), expected: useZero ? zeroExpected : [0.8859476, 0.1140524])
        }
        // The actor must serialize across Core AI's asynchronous run.
        try await withThrowingTaskGroup(of: Void.self) { group in
            for index in 0..<32 {
                group.addTask {
                    let useZero = index.isMultiple(of: 2)
                    let result = try await session.execute(["input": useZero ? zero : x])
                    check(result, expected: useZero ? zeroExpected : [0.8859476, 0.1140524])
                }
            }
            try await group.waitForAll()
        }
        check(first, expected: [0.8859476, 0.1140524])
        let resources = await session.resources
        precondition(resources.preparations == 1 && resources.inputAllocations == 1)
        precondition(resources.successfulCalls == 1034 && resources.ownedInputBytes >= 8)
        let secondary = await second.resources
        precondition(secondary.successfulCalls == 1 && secondary.inputAllocations == 1)
        await session.close()
        let closed = await session.resources
        precondition(closed.ownedInputBytes == 0)
        do {
            _ = try await session.execute(["input": x])
            fatalError("closed session accepted a call")
        } catch SessionError.closed { }
        check(try await second.execute(["input": x]), expected: [0.8859476, 0.1140524])
        await second.close()
        print("Core AI session: 1000 alternating calls, 32 concurrent requests, independent outputs and sessions, validation and close passed")
    }

    /// Resources of one session across bindings of the dynamic transformer:
    /// storage follows the current binding, the model is prepared once.
    static func dynamic(model: String, signature: String) async throws {
        let session = try await PreparedSession(
            modelURL: URL(fileURLWithPath: model), entrypoint: "transformer", policy: .auto,
            signature: RuntimeSignature(runtimeGraph: Data(contentsOf: URL(fileURLWithPath: signature))))
        precondition(session.inputPorts.map(\.shape) == [[-1, -1, 8]] && session.outputPort.shape == [-1, -1, 8])
        let start = await session.resources
        precondition(start.preparations == 1 && start.inputAllocations == 0 && start.ownedInputBytes == 0)
        var outputs: [[Int]: Tensor] = [:]
        for (index, binding) in [[1, 3, 8], [4, 7, 8], [1, 3, 8], [1, 3, 8]].enumerated() {
            let count = binding.reduce(1, *)
            let x = try Tensor(shape: binding, values: .float32((0..<count).map { Float(sin(Double($0) * 0.37) * 0.9) }))
            let result = try await session.execute(["x": x])
            precondition(result.shape == binding)
            if let earlier = outputs[binding] { precondition(earlier == result, "repeated binding differs") }
            outputs[binding] = result
            let resources = await session.resources
            precondition(resources.ownedInputBytes == count * 4, "storage follows the binding")
            precondition(resources.inputAllocations == [1, 2, 3, 3][index], "storage is reused for the same binding")
            precondition(resources.preparations == 1 && resources.successfulCalls == index + 1)
        }
        do {
            _ = try await session.execute(["x": try Tensor(shape: [2, 8], values: .float32(Array(repeating: 0, count: 16)))])
            fatalError("wrong rank accepted")
        } catch SessionError.invalid { }
        let rejected = await session.resources
        precondition(rejected.inputAllocations == 3 && rejected.ownedInputBytes == 96 && rejected.successfulCalls == 4)
        await session.close()
        let closed = await session.resources
        precondition(closed.ownedInputBytes == 0)
        print("Core AI dynamic session: one preparation, storage per binding (1x3, 4x7, 1x3), rejection before writes and close passed")
    }

    static func check(_ actual: Tensor, expected: [Float]) {
        precondition(actual.shape == [1, 2])
        guard case .float32(let values) = actual.values else { fatalError("wrong dtype") }
        precondition(values.count == expected.count)
        for (a, b) in zip(values, expected) {
            precondition(a.isFinite && abs(a - b) <= 1e-5 + 1e-5 * abs(b), "\(a) vs \(b)")
        }
    }
}
