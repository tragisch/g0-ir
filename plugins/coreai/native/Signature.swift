import Foundation

/// One input axis of a runtime graph: a fixed extent, a declared runtime
/// dimension or an anonymous extent.
public enum PortDimension: Equatable, Sendable {
    case fixed(Int)
    case symbol(String)
    case free
}

/// The input dimensions and bounds of a G0-IR runtime graph (runtime version
/// 1). An authored Core AI model only marks dynamic dimensions; which inputs
/// share a runtime dimension is known from the runtime graph. Core AI may
/// abort the process on extents that a valid binding cannot produce, so a
/// session with dynamic ports checks every request against this signature.
public struct RuntimeSignature: Sendable {
    public let ports: [String: [PortDimension]]
    public let bounds: [String: ClosedRange<Int>]

    public init(ports: [String: [PortDimension]], bounds: [String: ClosedRange<Int>]) {
        self.ports = ports
        self.bounds = bounds
    }

    /// Reads the signature from a runtime graph envelope.
    public init(runtimeGraph data: Data) throws {
        guard let envelope = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              envelope["runtime_version"] as? Int == 1,
              let graph = envelope["graph"] as? [String: Any],
              let inputs = graph["inputs"] as? [Int],
              let values = graph["values"] as? [[String: Any]] else {
            throw SessionError.invalid("signature: expected a runtime_version 1 graph")
        }
        var bounds: [String: ClosedRange<Int>] = [:]
        for (name, declaration) in envelope["dimensions"] as? [String: [String: Int]] ?? [:] {
            let minimum = declaration["min"] ?? 0
            bounds[name] = minimum...(declaration["max"] ?? Int.max)
        }
        var ports: [String: [PortDimension]] = [:]
        for id in inputs {
            guard values.indices.contains(id), let name = values[id]["name"] as? String,
                  let tensor = values[id]["tensor"] as? [String: Any],
                  let shape = tensor["shape"] as? [Any] else {
                throw SessionError.invalid("signature: invalid input value \(id)")
            }
            ports[name] = try shape.map { dimension in
                switch dimension {
                case let extent as Int where extent >= 0: return .fixed(extent)
                case let symbol as String where bounds[symbol] != nil: return .symbol(symbol)
                case is NSNull: return .free
                default: throw SessionError.invalid("signature: unsupported dimension \(dimension) of \(name)")
                }
            }
        }
        self.init(ports: ports, bounds: bounds)
    }

    /// The port agrees with the authored model: same rank, the model's fixed
    /// extents fixed here and its dynamic dimensions declared or anonymous.
    func check(_ port: TensorPort) throws {
        guard let dimensions = ports[port.name], dimensions.count == port.shape.count,
              zip(dimensions, port.shape).allSatisfy({ dimension, extent in
                  switch dimension {
                  case .fixed(let fixed): fixed == extent
                  case .symbol, .free: extent == -1
                  }
              }) else {
            throw SessionError.invalid("signature does not match model port \(port.name) \(port.shape)")
        }
    }

    /// Every runtime dimension has one extent across all inputs, within its
    /// bounds.
    func bind(_ tensors: [String: Tensor]) throws {
        var binding: [String: Int] = [:]
        for (name, dimensions) in ports.sorted(by: { $0.key < $1.key }) {
            guard let shape = tensors[name]?.shape, shape.count == dimensions.count else { continue }
            for (axis, (dimension, extent)) in zip(dimensions, shape).enumerated() {
                guard case .symbol(let symbol) = dimension else { continue }
                if let bound = binding[symbol], bound != extent {
                    throw SessionError.invalid("\(name) dimension \(axis): `\(symbol)`=\(extent) conflicts with \(bound)")
                }
                guard bounds[symbol]!.contains(extent) else {
                    throw SessionError.invalid("\(name) dimension \(axis): `\(symbol)`=\(extent) outside its bounds")
                }
                binding[symbol] = extent
            }
        }
    }
}
