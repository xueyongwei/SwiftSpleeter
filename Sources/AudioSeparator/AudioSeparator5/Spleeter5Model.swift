import CoreML

struct Spleeter5Model: SpleeterModelProtocol {
    let model: MLModel

    var maskFeatureNames: Stems5<String> {
        Stems5(
            vocals: "vocalsMask",
            piano: "pianoMask",
            drums: "drumsMask",
            bass: "bassMask",
            other: "otherMask"
        )
    }

    func mapStems(
        _ strings: Stems5<String>,
        _ transform: (String) throws -> MLMultiArray
    ) rethrows -> Stems5<MLMultiArray> {
        try strings.mapStems(transform)
    }
}
