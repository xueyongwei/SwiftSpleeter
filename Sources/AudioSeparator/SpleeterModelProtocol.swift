import CoreML

protocol SpleeterModelProtocol {
    associatedtype MLMultiArrayStems: StemsProtocol where MLMultiArrayStems.Value == MLMultiArray
    associatedtype StringStems: StemsProtocol where StringStems.Value == String

    var model: MLModel { get }

    /// Construct Spleeter2Model instance with an existing MLModel object.
    ///
    /// Usually the application does not use this initializer unless it makes a subclass of Spleeter2Model.
    /// Such application may want to use `MLModel(contentsOfURL:configuration:)`
    /// and `Spleeter2Model.urlOfModelInThisBundle` to create a MLModel object to pass-in.
    ///
    /// - Parameter model: MLModel object
    init(model: MLModel)

    var maskFeatureNames: StringStems { get }

    func mapStems(
        _ strings: StringStems,
        _ transform: (String) throws -> MLMultiArray
    ) rethrows -> MLMultiArrayStems
}

public enum SpleeterModelError: Error {
    case invalidFeatureName(_ featureName: String)
}

/// Model Prediction Input Type
final class SpleeterModelInput: MLFeatureProvider {
    /// magnitude as 2 × frequencyLimit × length 3-dimensional array of floats
    var magnitude: MLMultiArray

    var featureNames: Set<String> { ["magnitude"] }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        if featureName == "magnitude" {
            return MLFeatureValue(multiArray: magnitude)
        }
        return nil
    }

    init(magnitude: MLMultiArray) {
        self.magnitude = magnitude
    }
}

/// Model Prediction Output Type
class SpleeterModelOutput: MLFeatureProvider {
    /// Source provided by CoreML
    private let provider: MLFeatureProvider

    /// Output mask as 2 × frequencyLimit × length × 1 4-dimensional array of floats
    func maskMultiArray(for featureName: String) throws -> MLMultiArray {
        guard let multiArray = provider.featureValue(for: featureName)?.multiArrayValue else {
            throw SpleeterModelError.invalidFeatureName(featureName)
        }
        return multiArray
    }

    var featureNames: Set<String> {
        provider.featureNames
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        provider.featureValue(for: featureName)
    }

    required init(features: MLFeatureProvider) {
        provider = features
    }
}

/// Class for model loading and prediction
extension SpleeterModelProtocol {
    /// Construct Spleeter2Model instance with explicit path to mlmodelc file
    /// - Parameter modelURL: The file url of the model
    /// - Throws: An error that describes the problem
    init(contentsOf modelURL: URL, computeUnits: MLComputeUnits = .all) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        try self.init(model: MLModel(contentsOf: modelURL, configuration: configuration))
    }

    /// Make an asynchronous prediction using the structured interface
    ///
    /// It uses the default function if the model has multiple functions.
    ///
    /// - Parameters:
    ///   - magnitude: 2 × frequencyLimit × length 3-dimensional tensor of floats
    ///   - options: Prediction options
    /// - Throws: An error that describes the problem
    /// - Returns: The result of the prediction as Spleeter2ModelOutput
    func prediction(
        magnitude: MLMultiArray,
        options: MLPredictionOptions = MLPredictionOptions()
    ) async throws -> MLMultiArrayStems {
        let input = SpleeterModelInput(magnitude: magnitude)
        let outFeatures = try model.prediction(from: input, options: options)
        let output = SpleeterModelOutput(features: outFeatures)
        return try mapStems(maskFeatureNames) {
            try output.maskMultiArray(for: $0)
        }
    }
}
