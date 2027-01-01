package org.brain4j.core;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import org.brain4j.core.layer.impl.mamba.Mamba1;
import org.brain4j.core.layer.impl.mamba.Mamba2;
import org.brain4j.core.layer.impl.mamba.Mamba3;
import org.brain4j.core.layer.impl.mamba.MambaLayer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

import static org.brain4j.math.commons.Range.all;
import static org.brain4j.math.commons.Range.interval;
import static org.junit.jupiter.api.Assertions.*;

@EnabledIfEnvironmentVariable(named = "BRAIN4J_TEST_GPU", matches = "true")
class MambaGpuTest {

    @Test
    void matchesCpuAcrossWarpBoundariesAndRecycledBuffers() {
        var device = new Device(0);
        try {
            Brain4J.initKernels(device);
            compare(device);
            for (String kernel : List.of("mamba_conv", "mamba_rotary", "mamba_scan", "mamba_bc")) {
                assertNotNull(KernelFactory.create(device, kernel));
            }
        } finally {
            device.closeResources();
            device.free();
        }
    }

    static void compare(Device device) {
        for (var cpu : List.of(new Mamba1(35), new Mamba2(34, 4),
                new Mamba3(36, 4, 1), new Mamba3(36, 4, 3),
                new Mamba2(new MambaLayer.Config(2, 6, 1, 4, 1, 1)))) {
            int time = cpu.config().convWidth() == 1 ? 1 : 9;
            var rng = new Random(71);
            ModelLayout.of(Shape.of(time, 8), cpu).compile(42);
            // Break symmetry between ranks and make both trapezoid endpoints significant.
            cpu.param("dt_bias").fill(() -> rng.nextDouble(-1.25, 0.25));
            if (cpu.config().mimoRank() > 1) cpu.param("mimo_x").fill(() -> rng.nextDouble(0.1, 0.6));
            var gpu = cpu.copy();
            gpu.to(device);
            var x = Tensors.zeros(2, time, 8).fill(rng::nextGaussian);
            var dy = Tensors.zerosLike(x).fill(rng::nextGaussian);
            var input = x.to(device).withGrad();
            var y = cpu.forward(StatesCache.withTraining(), x.withGrad());
            var z = gpu.forward(StatesCache.withTraining(), input);
            check("output", y, z);
            y.backward(dy);
            z.backward(dy.to(device));
            check("input", x.grad(), input.grad());
            cpu.parameters().forEach((key, w) -> check(key, w.grad(), gpu.param(key).grad()));
            device.closeResources();

            // backward() creates a unit gradient. It must enter the graph on the same device as y.
            cpu.resetGrad();
            gpu.resetGrad();
            var fresh = x.to(device).withGrad();
            cpu.forward(StatesCache.withTraining(), x.withGrad()).backward();
            gpu.forward(StatesCache.withTraining(), fresh).backward();
            check("unit gradient", x.grad(), fresh.grad());
            device.closeResources();

            cpu.freeze();
            gpu.freeze();
            x.noGrad();
            var other = x.mul(-0.7);
            var expected = cpu.forward(null, other);
            // Alternate prompts and recycle the pool after every prediction.
            try (var a = StatesCache.forDecoding(9); var b = StatesCache.forDecoding(9)) {
                for (int length : time == 1 ? new int[] {1} : new int[] {1, 4, 1, 3}) {
                    var range = interval(a.position(), a.position() + length);
                    assertThrows(IllegalArgumentException.class, () -> gpu.forward(a, x));
                    check("first", y.slice(all(), range), gpu.forward(a, x.slice(all(), range).to(device)));
                    a.advance(length);
                    device.closeResources();
                    check("second", expected.slice(all(), range), gpu.forward(b, other.slice(all(), range).to(device)));
                    b.advance(length);
                    device.closeResources();
                }
            }
        }
        // Past the transient, a constant drive depends only on the difference between successive phases.
        var layer = new Mamba3(8, 4, 2);
        ModelLayout.of(Shape.of(32768, 2), layer).compile(17);
        layer.param("dt_bias").fill(1.2f);
        layer.param("in_proj").fill(0.47f);
        layer.param("out_proj").fill(0.5f);
        layer.freeze().to(device);
        float[] output = layer.forward(null, Tensors.ones(1, 32768, 2).to(device)).data();
        for (int i = 128; i < output.length; i++) assertEquals(output[128], output[i], 4e-5f);
        device.closeResources();
    }

    private static void check(String name, Tensor cpu, Tensor gpu) {
        assertInstanceOf(GpuTensor.class, gpu, name);
        assertArrayEquals(cpu.shape().dims(), gpu.shape().dims(), name);
        float[] want = cpu.data(), got = gpu.data();
        for (int i = 0; i < want.length; i++) {
            assertEquals(want[i], got[i], 2e-5f * (1 + Math.abs(want[i])), name + "[" + i + "]");
        }
    }
}
