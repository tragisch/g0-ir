import CoreAI
import Foundation

public enum SessionError: Error, CustomStringConvertible, Sendable {
    case invalid(String)
    case closed

    public var description: String {
        switch self {
        case .invalid(let message): message
        case .closed: "Core AI session is closed"
        }
    }
}

public enum ComputePolicy: String, Codable, CaseIterable, Sendable {
    case auto, cpu, gpu, ane

    private var kind: ComputeUnitKind? {
        switch self {
        case .auto: nil
        case .cpu: .cpu
        case .gpu: .gpu
        case .ane: .neuralEngine
        }
    }

    public static var available: [ComputePolicy] {
        allCases.filter { policy in
            guard let kind = policy.kind else { return true }
            return ComputeUnitKind.availableKinds.contains(kind)
        }
    }

    func options() throws -> SpecializationOptions {
        guard Self.available.contains(self) else {
            throw SessionError.invalid("requested compute policy \(rawValue) is unavailable")
        }
        switch self {
        case .auto: return .default
        case .cpu: return .cpuOnly
        case .gpu, .ane: return SpecializationOptions(preferredComputeUnitKind: kind!)
        }
    }
}

public struct SessionResources: Codable, Equatable, Sendable {
    public fileprivate(set) var preparations = 0
    public fileprivate(set) var inputAllocations = 0
    public fileprivate(set) var ownedInputBytes = 0
    public fileprivate(set) var successfulCalls = 0
}

public struct PreparationTiming: Codable, Equatable, Sendable {
    public let modelLoadNanoseconds: UInt64
    public let functionLoadNanoseconds: UInt64
    public let inputPreparationNanoseconds: UInt64
}

/// A model port. Dynamic dimensions, which a runtime graph leaves to each
/// call, are `-1`.
public struct TensorPort: Codable, Equatable, Sendable {
    public let name: String
    public let shape: [Int]
    public let dtype: TensorDType

    init(name: String, descriptor: InferenceValue.Descriptor?) throws {
        guard case .ndArray(let array) = descriptor else {
            throw SessionError.invalid("\(name): expected an NDArray port")
        }
        guard array.interleaveLayout == nil else {
            throw SessionError.invalid("\(name): expected a noninterleaved tensor")
        }
        self.name = name
        if array.hasDynamicShape {
            self.shape = array.shape.map { $0 >= 0 ? $0 : -1 }
        } else {
            _ = try elementCount(array.shape)
            self.shape = array.shape
        }
        self.dtype = try TensorDType(array.scalarType)
    }

    public var isDynamic: Bool { shape.contains(-1) }

    /// Rank and fixed extents agree; dynamic dimensions accept any extent.
    func accepts(_ shape: [Int]) -> Bool {
        shape.count == self.shape.count
            && zip(shape, self.shape).allSatisfy { actual, declared in
                actual >= 0 && (declared == -1 || declared == actual)
            }
    }
}

/// A concrete model/function with owned, reusable input storage. Calls and
/// close are serialized across the asynchronous Core AI invocation.
public actor PreparedSession {
    public nonisolated let policy: ComputePolicy
    public nonisolated let inputPorts: [TensorPort]
    public nonisolated let outputPort: TensorPort
    public nonisolated let preparationTiming: PreparationTiming
    public nonisolated let signature: RuntimeSignature?
    public private(set) var resources: SessionResources

    private var model: AIModel?
    private var function: InferenceFunction?
    private var descriptors: [String: NDArrayDescriptor]
    private var dynamicBytes: [String: Int] = [:]
    private var inputs: [String: NDArray]
    private var executing = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    /// `signature` is required for models with dynamic dimensions.
    public init(modelURL: URL, entrypoint: String, policy: ComputePolicy = .auto,
                signature: RuntimeSignature? = nil) async throws {
        let start = DispatchTime.now().uptimeNanoseconds
        let model = try await AIModel(contentsOf: modelURL, options: policy.options())
        let modelLoaded = DispatchTime.now().uptimeNanoseconds
        guard let function = try model.loadFunction(named: entrypoint) else {
            throw SessionError.invalid("model has no function named \(entrypoint)")
        }
        let functionLoaded = DispatchTime.now().uptimeNanoseconds
        let descriptor = function.descriptor
        guard descriptor.stateNames.isEmpty, descriptor.outputNames.count == 1,
              let outputName = descriptor.outputNames.first else {
            throw SessionError.invalid("expected a stateless, single-output Core AI function")
        }
        let ports = try descriptor.inputNames.map {
            try TensorPort(name: $0, descriptor: descriptor.inputDescriptor(of: $0))
        }
        self.outputPort = try TensorPort(name: outputName, descriptor: descriptor.outputDescriptor(of: outputName))
        // coreai-core 1.0.0b2 on macOS 27.4 returns a batched MatMul with
        // wrong extents inside the dynamic transformer when specialized for
        // the CPU only; auto, GPU and Neural Engine preferences are correct.
        if policy == .cpu, ports.contains(where: \.isDynamic) || outputPort.isDynamic {
            throw SessionError.invalid("the cpu policy is unsupported for models with dynamic dimensions")
        }
        if ports.contains(where: \.isDynamic) {
            guard let signature else {
                throw SessionError.invalid("a model with dynamic dimensions needs its runtime graph signature")
            }
            for port in ports { try signature.check(port) }
        }
        self.signature = signature
        self.policy = policy
        self.inputPorts = ports
        self.model = model
        self.function = function
        var resources = SessionResources()
        resources.preparations = 1
        var descriptors: [String: NDArrayDescriptor] = [:]
        var inputs: [String: NDArray] = [:]
        for port in ports {
            guard case .ndArray(let tensorDescriptor) = descriptor.inputDescriptor(of: port.name) else {
                throw SessionError.invalid("missing tensor descriptor for \(port.name)")
            }
            descriptors[port.name] = tensorDescriptor
            // Dynamic ports receive storage for the binding of their first call.
            guard !port.isDynamic else { continue }
            let (total, overflow) = resources.ownedInputBytes.addingReportingOverflow(tensorDescriptor.minimumByteCount)
            guard !overflow else { throw SessionError.invalid("input storage size overflows") }
            inputs[port.name] = NDArray(descriptor: tensorDescriptor)
            resources.ownedInputBytes = total
            resources.inputAllocations += 1
        }
        self.descriptors = descriptors
        self.inputs = inputs
        self.resources = resources
        self.preparationTiming = PreparationTiming(
            modelLoadNanoseconds: modelLoaded - start,
            functionLoadNanoseconds: functionLoaded - modelLoaded,
            inputPreparationNanoseconds: DispatchTime.now().uptimeNanoseconds - functionLoaded
        )
    }

    private func acquire() async {
        if executing {
            await withCheckedContinuation { waiting.append($0) }
        } else {
            executing = true
        }
    }

    private func release() {
        if waiting.isEmpty {
            executing = false
        } else {
            waiting.removeFirst().resume()
        }
    }

    public func execute(_ tensors: [String: Tensor]) async throws -> Tensor {
        try await execute(tensors) { function, inputs in
            try await function.run(inputs: inputs)
        }
    }

    // Keep the invocation boundary testable so a runtime error can be
    // reproduced after input storage has been updated and before any result
    // is published. Both paths use the same session and serialization guard.
    package func execute(
        _ tensors: [String: Tensor],
        invoke: @Sendable (InferenceFunction, [String: NDArray]) async throws -> InferenceFunction.Outputs
    ) async throws -> Tensor {
        await acquire()
        defer { release() }
        try Task.checkCancellation()
        guard let function else { throw SessionError.closed }
        guard tensors.count == inputPorts.count else {
            throw SessionError.invalid("input names must match \(inputPorts.map(\.name))")
        }
        // Validate every input before updating any prepared storage.
        for port in inputPorts {
            guard let tensor = tensors[port.name], port.accepts(tensor.shape), tensor.dtype == port.dtype else {
                throw SessionError.invalid("\(port.name): expected \(port.dtype.rawValue) \(port.shape)")
            }
        }
        try signature?.bind(tensors)
        // Size storage of dynamic ports for this binding; storage of an
        // earlier binding is released, so owned bytes follow the current one.
        for port in inputPorts where port.isDynamic {
            let shape = tensors[port.name]!.shape
            guard inputs[port.name]?.shape != shape else { continue }
            // Contiguous storage for the resolved shape; the descriptor's
            // preferred strides still describe the declared dynamic shape.
            var strides = Array(repeating: 1, count: shape.count)
            for axis in shape.indices.dropLast().reversed() {
                strides[axis] = strides[axis + 1] * Swift.max(shape[axis + 1], 1)
            }
            let storage = NDArray(shape: shape, scalarType: port.dtype.scalarType, strides: strides)
            let (bytes, large) = try elementCount(shape).multipliedReportingOverflow(by: port.dtype.byteWidth)
            guard !large else { throw SessionError.invalid("input storage size overflows") }
            let (total, overflow) = (resources.ownedInputBytes - (dynamicBytes[port.name] ?? 0)).addingReportingOverflow(bytes)
            guard !overflow else { throw SessionError.invalid("input storage size overflows") }
            inputs[port.name] = storage
            dynamicBytes[port.name] = bytes
            resources.ownedInputBytes = total
            resources.inputAllocations += 1
        }
        for port in inputPorts {
            write(tensors[port.name]!, to: &inputs[port.name]!)
        }
        var outputs = try await invoke(function, inputs)
        guard outputs.count == 1, let value = outputs.remove(outputPort.name), let array = value.ndArray else {
            throw SessionError.invalid("missing output \(outputPort.name)")
        }
        let result = try read(array)
        guard outputPort.accepts(result.shape), result.dtype == outputPort.dtype else {
            throw SessionError.invalid("output shape or dtype differs from model descriptor")
        }
        resources.successfulCalls += 1
        return result
    }

    public func close() async {
        await acquire()
        defer { release() }
        inputs.removeAll()
        descriptors.removeAll()
        dynamicBytes.removeAll()
        function = nil
        model = nil
        resources.ownedInputBytes = 0
    }
}
