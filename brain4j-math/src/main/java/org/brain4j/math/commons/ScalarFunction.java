package org.brain4j.math.commons;

/**
 * Named scalar mappings whose values and derivatives can be reconstructed after export.
 */
public enum ScalarFunction implements D2DFunction {
    ABS(Math::abs, Math::signum),
    COS(Math::cos, x -> -Math.sin(x)),
    EXP(Math::exp, Math::exp),
    LOG(Math::log, x -> 1 / x),
    NEG(x -> -x, x -> -1),
    SIN(Math::sin, Math::cos),
    SQRT(Math::sqrt, x -> 0.5 / Math.sqrt(x));

    private final D2DFunction function;
    private final D2DFunction derivative;

    ScalarFunction(D2DFunction function, D2DFunction derivative) {
        this.function = function;
        this.derivative = derivative;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double apply(double input) {
        return function.apply(input);
    }

    /**
     * Returns the slope used by autograd.
     *
     * @return the derivative evaluated at the input
     */
    public D2DFunction derivative() {
        return derivative;
    }
}
