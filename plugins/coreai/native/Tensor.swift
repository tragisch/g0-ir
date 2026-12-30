import CoreAI
import Foundation

public enum TensorDType: String, Codable, Sendable {
    case float32, float16, bfloat16, int32, int64, bool

    var scalarType: NDArray.ScalarType {
        switch self {
        case .float32: .float32
        case .float16: .float16
        case .bfloat16: .bfloat16
        case .int32: .int32
        case .int64: .int64
        case .bool: .bool
        }
    }

    var byteWidth: Int {
        switch self {
        case .float32, .int32: 4
        case .float16, .bfloat16: 2
        case .int64: 8
        case .bool: 1
        }
    }

    init(_ scalarType: NDArray.ScalarType) throws {
        switch scalarType {
        case .float32: self = .float32
        case .float16: self = .float16
        case .bfloat16: self = .bfloat16
        case .int32: self = .int32
        case .int64: self = .int64
        case .bool: self = .bool
        default: throw SessionError.invalid("unsupported scalar type \(scalarType)")
        }
    }
}

public enum TensorValues: Sendable, Equatable {
    case float32([Float])
    case float16([Float16])
    // Store bfloat16 as its IEEE 16-bit representation.
    case bfloat16([UInt16])
    case int32([Int32])
    case int64([Int64])
    case bool([Bool])

    var dtype: TensorDType {
        switch self {
        case .float32: .float32
        case .float16: .float16
        case .bfloat16: .bfloat16
        case .int32: .int32
        case .int64: .int64
        case .bool: .bool
        }
    }

    var count: Int {
        switch self {
        case .float32(let values): values.count
        case .float16(let values): values.count
        case .bfloat16(let values): values.count
        case .int32(let values): values.count
        case .int64(let values): values.count
        case .bool(let values): values.count
        }
    }
}

public struct Tensor: Codable, Sendable, Equatable {
    public let shape: [Int]
    public let values: TensorValues
    public var dtype: TensorDType { values.dtype }

    public init(shape: [Int], values: TensorValues) throws {
        guard try elementCount(shape) == values.count else {
            throw SessionError.invalid("data length does not match shape \(shape)")
        }
        self.shape = shape
        self.values = values
    }

    private enum CodingKeys: String, CodingKey { case shape, dtype, data }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let shape = try container.decode([Int].self, forKey: .shape)
        let dtype = try container.decodeIfPresent(TensorDType.self, forKey: .dtype) ?? .float32
        let values: TensorValues = switch dtype {
        case .float32: .float32(try container.decode([Float].self, forKey: .data))
        case .float16: .float16(try container.decode([Float].self, forKey: .data).map(Float16.init))
        case .bfloat16: .bfloat16(try container.decode([Float].self, forKey: .data).map(bfloat16Bits))
        case .int32: .int32(try container.decode([Int32].self, forKey: .data))
        case .int64: .int64(try container.decode([Int64].self, forKey: .data))
        case .bool: .bool(try container.decode([Bool].self, forKey: .data))
        }
        try self.init(shape: shape, values: values)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(shape, forKey: .shape)
        try container.encode(dtype, forKey: .dtype)
        switch values {
        case .float32(let data): try container.encode(data, forKey: .data)
        case .float16(let data): try container.encode(data.map(Float.init), forKey: .data)
        case .bfloat16(let data):
            try container.encode(data.map { Float(bitPattern: UInt32($0) << 16) }, forKey: .data)
        case .int32(let data): try container.encode(data, forKey: .data)
        case .int64(let data): try container.encode(data, forKey: .data)
        case .bool(let data): try container.encode(data, forKey: .data)
        }
    }
}

func elementCount(_ shape: [Int]) throws -> Int {
    guard shape.allSatisfy({ $0 >= 0 }) else {
        throw SessionError.invalid("invalid concrete shape \(shape)")
    }
    var count = 1
    for extent in shape {
        let (product, overflow) = count.multipliedReportingOverflow(by: extent)
        guard !overflow else { throw SessionError.invalid("tensor element count overflows") }
        count = product
    }
    return count
}

private func bfloat16Bits(_ value: Float) -> UInt16 {
    let bits = value.bitPattern
    if value.isNaN { return UInt16(truncatingIfNeeded: bits >> 16) | 0x0040 }
    // Round to nearest, ties to even.
    return UInt16(truncatingIfNeeded: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) >> 16)
}

private func offset(_ index: Int, shape: [Int], strides: [Int]) -> Int {
    var index = index
    var result = 0
    for axis in shape.indices.reversed() {
        result += (index % shape[axis]) * strides[axis]
        index /= shape[axis]
    }
    return result
}

private func isContiguous(shape: [Int], strides: [Int]) -> Bool {
    var expected = 1
    for axis in shape.indices.reversed() {
        if shape[axis] > 1 && strides[axis] != expected { return false }
        expected *= shape[axis]
    }
    return true
}

private func write<Scalar: BitwiseCopyable>(_ values: [Scalar], to array: inout NDArray) {
    guard !values.isEmpty else { return }
    let contiguous = isContiguous(shape: array.shape, strides: array.strides)
    let shape = array.shape
    let strides = array.strides
    array.mutableRawView().withUnsafeMutableBytes { raw, _, _ in
        let pointer = raw.assumingMemoryBound(to: Scalar.self)
        if contiguous {
            values.withUnsafeBufferPointer { source in
                if let base = source.baseAddress { pointer.update(from: base, count: source.count) }
            }
        } else {
            for index in values.indices { pointer[offset(index, shape: shape, strides: strides)] = values[index] }
        }
    }
}

func write(_ tensor: Tensor, to array: inout NDArray) {
    switch tensor.values {
    case .float32(let values): write(values, to: &array)
    case .float16(let values): write(values, to: &array)
    case .bfloat16(let values): write(values, to: &array)
    case .int32(let values): write(values, to: &array)
    case .int64(let values): write(values, to: &array)
    case .bool(let values): write(values.map { UInt8($0 ? 1 : 0) }, to: &array)
    }
}

private func read<Scalar: BitwiseCopyable>(_ array: NDArray, as: Scalar.Type) throws -> [Scalar] {
    let shape = array.shape
    let strides = array.strides
    let count = try elementCount(shape)
    guard count > 0 else { return [] }
    let contiguous = isContiguous(shape: shape, strides: strides)
    return array.rawView().withUnsafeBytes { raw, _, _ in
        let pointer = raw.assumingMemoryBound(to: Scalar.self)
        if contiguous { return Array(UnsafeBufferPointer(start: pointer, count: count)) }
        return (0..<count).map { pointer[offset($0, shape: shape, strides: strides)] }
    }
}

func read(_ array: NDArray) throws -> Tensor {
    guard array.interleaveLayout == nil else {
        throw SessionError.invalid("interleaved output is unsupported")
    }
    let dtype = try TensorDType(array.scalarType)
    let values: TensorValues = switch dtype {
    case .float32: .float32(try read(array, as: Float.self))
    case .float16: .float16(try read(array, as: Float16.self))
    case .bfloat16: .bfloat16(try read(array, as: UInt16.self))
    case .int32: .int32(try read(array, as: Int32.self))
    case .int64: .int64(try read(array, as: Int64.self))
    case .bool: .bool(try read(array, as: UInt8.self).map { $0 != 0 })
    }
    return try Tensor(shape: array.shape, values: values)
}
