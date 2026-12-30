import Foundation
import CoreAIRuntimeSession

@main
struct Runner {
    static func main() async {
        do {
            try await run(Array(CommandLine.arguments.dropFirst()))
        } catch {
            FileHandle.standardError.write(Data("Core AI: \(error)\n".utf8))
            exit(1)
        }
    }

    static func run(_ arguments: [String]) async throws {
        if arguments == ["--available-compute"] {
            print(try json(ComputePolicy.available))
            return
        }
        if arguments == ["--help"] {
            print("Usage: g0-ir-coreai-run MODEL ENTRYPOINT INPUTS.json|--stdin|--describe [--compute auto|cpu|gpu|ane] [--signature RUNTIME_GRAPH.json]")
            return
        }
        guard arguments.count >= 3, arguments.count.isMultiple(of: 2) == false else {
            throw SessionError.invalid("expected MODEL ENTRYPOINT INPUTS.json|--stdin|--describe [--compute POLICY] [--signature RUNTIME_GRAPH.json]")
        }
        var policy = ComputePolicy.auto
        var signature: RuntimeSignature?
        var options = arguments[3...].makeIterator()
        var seen = Set<String>()
        while let flag = options.next(), let value = options.next() {
            guard seen.insert(flag).inserted else { throw SessionError.invalid("duplicate \(flag)") }
            switch flag {
            case "--compute":
                guard let selected = ComputePolicy(rawValue: value) else {
                    throw SessionError.invalid("expected --compute auto|cpu|gpu|ane")
                }
                policy = selected
            case "--signature":
                signature = try RuntimeSignature(runtimeGraph: Data(contentsOf: URL(fileURLWithPath: value)))
            default:
                throw SessionError.invalid("unknown option \(flag)")
            }
        }
        let session = try await PreparedSession(modelURL: URL(fileURLWithPath: arguments[0]), entrypoint: arguments[1],
                                                policy: policy, signature: signature)
        if arguments[2] == "--describe" {
            let description = Description(policy: policy, available: ComputePolicy.available,
                                          inputPorts: session.inputPorts, outputPort: session.outputPort,
                                          mayFallBack: policy == .gpu || policy == .ane)
            try write(description)
        } else if arguments[2] == "--stdin" {
            // A response per JSON line; validation failures leave the session usable.
            while let line = readLine() {
                do {
                    let request = try JSONDecoder().decode([String: Tensor].self, from: Data(line.utf8))
                    let output = try await session.execute(request)
                    try write(Response(output: output, error: nil))
                } catch {
                    try write(Response(output: nil, error: String(describing: error)))
                }
            }
        } else {
            let data = try Data(contentsOf: URL(fileURLWithPath: arguments[2]))
            let request = try JSONDecoder().decode([String: Tensor].self, from: data)
            print(try json(await session.execute(request)))
        }
        await session.close()
    }

    struct Response: Codable {
        let output: Tensor?
        let error: String?
    }

    struct Description: Codable {
        let policy: ComputePolicy
        let available: [ComputePolicy]
        let inputPorts: [TensorPort]
        let outputPort: TensorPort
        let mayFallBack: Bool
    }

    static func json<T: Encodable>(_ value: T) throws -> String {
        String(decoding: try JSONEncoder().encode(value), as: UTF8.self)
    }

    static func write<T: Encodable>(_ value: T) throws {
        FileHandle.standardOutput.write(Data((try json(value) + "\n").utf8))
    }
}
