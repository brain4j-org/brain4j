package org.brain4j.examples;

import org.brain4j.core.Brain4J;
import org.brain4j.math.gpu.device.Device;

/**
 * Selects CPU execution by default and manages the optional GPU for one example.
 *
 * @param device the initialized GPU, or {@code null} for CPU execution
 */
public record ExampleDevice(Device device) implements AutoCloseable {

    /**
     * Opens the first GPU only when requested with {@code --gpu}.
     *
     * @return the selected execution device
     */
    public static ExampleDevice open(String[] args) {
        if (args.length == 0) {
            System.out.println("Running on CPU");
            return new ExampleDevice(null);
        }

        if (args.length != 1 || !args[0].equals("--gpu")) {
            throw new IllegalArgumentException("Run without arguments for CPU or pass --gpu.");
        }

        Device device = Brain4J.firstDevice().orElseThrow(() ->
            new IllegalStateException("No GPU found. Run without --gpu to use the CPU."));

        System.out.println("Running on " + device.name());
        return new ExampleDevice(device);
    }

    /**
     * Releases the GPU resources after the example finishes.
     */
    @Override
    public void close() {
        if (device != null) {
            device.free();
        }
    }
}
