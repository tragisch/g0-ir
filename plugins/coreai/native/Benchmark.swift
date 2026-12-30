import Foundation
import CoreAIRuntimeSession

@main
struct Benchmark {
    static func main() async throws {
        // MODEL ENTRYPOINT INPUTS.json EXPECTED.json POLICY
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count == 5, let policy = ComputePolicy(rawValue: args[4]) else {
            throw SessionError.invalid("expected model, entrypoint, inputs, expected output and policy")
        }
        let decoder = JSONDecoder()
        let inputs = try decoder.decode([String: Tensor].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
        let expected = try decoder.decode(Tensor.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        guard case .float32(let reference) = expected.values else { throw SessionError.invalid("FP32 benchmark expected") }
        let start = DispatchTime.now().uptimeNanoseconds
        let session = try await PreparedSession(modelURL: URL(fileURLWithPath: args[0]), entrypoint: args[1], policy: policy)
        let setup = DispatchTime.now().uptimeNanoseconds - start
        let initial = await session.resources
        let preparation = session.preparationTiming
        let inputBytes = inputs.values.reduce(0) { count, tensor in
            count + tensor.shape.reduce(1, *) * MemoryLayout<Float>.size
        }
        for i in 0..<111 {
            let t = DispatchTime.now().uptimeNanoseconds
            let output = try await session.execute(inputs)
            let elapsed = DispatchTime.now().uptimeNanoseconds - t
            guard output.shape == expected.shape, case .float32(let values) = output.values, values.count == reference.count else {
                throw SessionError.invalid("benchmark output shape or dtype differs")
            }
            var error: Float = 0
            for (a, b) in zip(values, reference) {
                guard a.isFinite, abs(a-b) <= 1e-4 + 1e-4 * abs(b) else {
                    throw SessionError.invalid("output exceeds tolerance: \(a) vs \(b)")
                }
                error = max(error, abs(a-b))
            }
            let resources = await session.resources
            precondition(resources.inputAllocations == initial.inputAllocations && resources.preparations == 1)
            print("\(i) \(elapsed) \(error) \(setup) \(resources.inputAllocations) \(resources.ownedInputBytes) \(values.count * MemoryLayout<Float>.size) \(inputBytes) \(preparation.modelLoadNanoseconds) \(preparation.functionLoadNanoseconds) \(preparation.inputPreparationNanoseconds)")
        }
        await session.close()
    }
}
