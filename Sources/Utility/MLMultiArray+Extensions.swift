import CoreML

enum MLMultiArrayError: Error {
    case unsupportedDataType(MLMultiArrayDataType)
    case unexpectedShape([Int])
}

extension MLMultiArray {
    static func makeFloat32Array(shape: [Int]) throws -> MLMultiArray {
        try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float32)
    }

    var intShape: [Int] {
        shape.map(\.intValue)
    }

    private var intStrides: [Int] {
        strides.map(\.intValue)
    }

    func floatValue(at indices: [Int]) throws -> Float {
        guard dataType == .float32 else {
            throw MLMultiArrayError.unsupportedDataType(dataType)
        }

        let offset = linearOffset(for: indices)
        return dataPointer.bindMemory(to: Float.self, capacity: count)[offset]
    }

    func setFloatValue(_ value: Float, at indices: [Int]) throws {
        guard dataType == .float32 else {
            throw MLMultiArrayError.unsupportedDataType(dataType)
        }

        let offset = linearOffset(for: indices)
        dataPointer.bindMemory(to: Float.self, capacity: count)[offset] = value
    }

    private func linearOffset(for indices: [Int]) -> Int {
        zip(indices, intStrides).reduce(0) { partial, pair in
            partial + pair.0 * pair.1
        }
    }
}
