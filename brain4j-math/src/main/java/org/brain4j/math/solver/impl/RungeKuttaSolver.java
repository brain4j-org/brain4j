package org.brain4j.math.solver.impl;

import java.util.function.Function;

import org.brain4j.math.activation.Activations;
import org.brain4j.math.solver.NumericalSolver;
import org.brain4j.math.tensor.Tensor;

/**
 * Classical fourth-order Runge-Kutta solver. Use it for accurate stable ODE steps.
 */
public class RungeKuttaSolver implements NumericalSolver {

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor update(Tensor deltaTimestep, Tensor tauT, Tensor projInput,
                         Tensor hidden, Function<Tensor, Tensor> hiddenFunction) {
        Tensor alpha = deltaTimestep.broadcastLike(tauT).div(tauT);
        Tensor k1 = computeF(hidden, projInput, hiddenFunction);
        Tensor k2 = computeF(hidden.add(alpha.mul(k1).mul(0.5f)),
            projInput, hiddenFunction);
        Tensor k3 = computeF(hidden.add(alpha.mul(k2).mul(0.5f)),
            projInput, hiddenFunction);
        Tensor k4 = computeF(hidden.add(alpha.mul(k3)),
            projInput, hiddenFunction);
        Tensor increment = k1.add(k2.mul(2)).add(k3.mul(2)).add(k4)
            .mul(1.0f / 6.0f);
        hidden = hidden.add(alpha.mul(increment));

        return hidden;
    }

    private Tensor computeF(Tensor h, Tensor projInput, Function<Tensor, Tensor> hiddenFunction) {
        Tensor projHidden = hiddenFunction.apply(h);
        Tensor z = projInput.add(projHidden).activate(Activations.TANH.function());

        return z.add(h.mul(-1));
    }
}
