import CoreML

struct Spleeter2Model: SpleeterModelProtocol {
    let model: MLModel

    var maskFeatureNames: Stems2<String> {
        Stems2(
            vocals: "vocalsMask",
            accompaniment: "accompanimentMask"
        )
    }

    func mapStems(
        _ strings: Stems2<String>,
        _ transform: (String) throws -> MLMultiArray
    ) rethrows -> Stems2<MLMultiArray> {
        try strings.mapStems(transform)
    }
}
