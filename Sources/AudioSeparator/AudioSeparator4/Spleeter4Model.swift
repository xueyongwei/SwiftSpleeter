import CoreML

struct Spleeter4Model: SpleeterModelProtocol {
    let model: MLModel

    var maskFeatureNames: Stems4<String> {
        Stems4(
            vocals: "vocalsMask",
            drums: "drumsMask",
            bass: "bassMask",
            other: "otherMask"
        )
    }

    func mapStems(
        _ strings: Stems4<String>,
        _ transform: (String) throws -> MLMultiArray
    ) rethrows -> Stems4<MLMultiArray> {
        try strings.mapStems(transform)
    }
}
