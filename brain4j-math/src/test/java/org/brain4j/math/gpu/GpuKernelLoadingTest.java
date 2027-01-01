package org.brain4j.math.gpu;

import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.impl.GpuTensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

@EnabledIfEnvironmentVariable(named = "BRAIN4J_TEST_GPU", matches = "true")
class GpuKernelLoadingTest {

    @Test
    void aFailedOptionalKernelLeavesOtherGpuKernelsUsable() {
        Device device = new Device();
        try {
            GpuTensor.initKernels(device);
            assertNull(GpuContext.getModule(device, "mamba_conv"));
            assertNull(GpuContext.getModule(device, "mamba_rotary"));

            var attempts = new AtomicInteger();
            GpuContext.registerLazy(device, "mamba_rotary", () -> {
                attempts.incrementAndGet();
                throw new IllegalStateException("Optional shader unavailable");
            });

            var convolution = KernelFactory.create(device, "mamba_conv").function();
            assertSame(convolution, KernelFactory.create(device, "mamba_conv").function());
            assertEquals(0, attempts.get());
            assertThrows(IllegalStateException.class, () -> KernelFactory.create(device, "mamba_rotary"));
            assertEquals(1, attempts.get());
            assertArrayEquals(new float[] {2, 2}, Tensors.ones(2).to(device).add(1).data());
        } finally {
            device.closeResources();
            device.free();
            GpuContext.clearCache(device);
        }
    }
}
