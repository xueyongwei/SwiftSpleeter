extension Array where Element: Numeric {
    func paddedOrClamped(to targetLength: Int) -> [Element] {
        if count == targetLength {
            self
        } else if count < targetLength {
            self + Array(repeating: .zero, count: targetLength - count)
        } else {
            Array(prefix(targetLength))
        }
    }

    func subarray(in range: Range<Int>, paddedTo targetLength: Int) -> [Element] {
        let lowerBound = Swift.max(0, Swift.min(count, range.lowerBound))
        let upperBound = Swift.max(lowerBound, Swift.min(count, range.upperBound))
        return Array(self[lowerBound ..< upperBound]).paddedOrClamped(to: targetLength)
    }
}
