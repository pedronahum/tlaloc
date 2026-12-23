package io.tlaloc.runtime.pjrt

import io.tlaloc.core.DTensor
import io.tlaloc.core.F32
import io.tlaloc.core.HostBf16Storage
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.Shape
import io.tlaloc.core.hostF32
import io.tlaloc.nn.CapturedStep
import io.tlaloc.nn.DeviceOptimizerStep
import io.tlaloc.nn.Trainable
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import io.tlaloc.stablehlo.toStablehlo

/**
 * A training loop on the device for a [DeviceOptimizerStep] (`withDeviceAdamW`, `withDeviceSGD`,
 * `withDeviceMuon`): the trained parameters and the optimizer state stay on the device between
 * steps, the frozen parameters are uploaded once and read by every step, and only the loss comes
 * back to the host.
 *
 * With [donateParameters] (the default) the parameters and the state are donated to each step and
 * updated in place. Without it only the state is donated, so a step still holds the parameters it
 * started from, and [step] can drop its update (`keep`), as a loop that stops once the loss is
 * below a target does: a step returns the loss of the parameters it started from.
 *
 * The trainer owns the parameter and state buffers and closes them in [close]; [frozen] belongs to
 * the caller (it can be shared by several trainers or by a forward program).
 */
class DeviceTrainer(
    val session: PjrtSession,
    val device: DeviceOptimizerStep,
    parameters: List<PjrtBuffer>,
    val frozen: List<PjrtBuffer> = emptyList(),
    val donateParameters: Boolean = true,
) : AutoCloseable {
    private val step: CapturedStep = device.step

    init {
        require(parameters.size == step.parameterKeys.size) {
            "DeviceTrainer: ${parameters.size} parameters for a step that trains ${step.parameterKeys.size}"
        }
        require(frozen.size == step.frozenKeys.size) {
            "DeviceTrainer: ${frozen.size} frozen buffers for a step that reads ${step.frozenKeys.size}"
        }
    }

    /** The step program, AdamW (or the other optimizer) included, with its donations. */
    val program: String = PjrtSession.stablehloFor(
        fn = device.function,
        target = session.target,
        moeRaggedDot = session.moeRaggedDot,
        portableF32Dots = session.portableF32Dots,
        precision = session.portableF32DotPrecision,
        outputAliases = if (donateParameters) device.outputAliases else device.outputAliases.filterKeys { it >= device.stateOffset },
    )

    /** The trained parameters on the device, in [CapturedStep.parameterKeys] order. */
    var parameters: List<PjrtBuffer> = parameters
        private set

    private var state: List<PjrtBuffer> =
        device.initialState().zip(device.stateSlots) { zeros, slot -> session.bufferFromHostF32(zeros, slot.type.dims) }

    /** The number of steps whose update was kept. */
    var steps: Int = 0
        private set

    /** Compiles [program] now (idempotent); the first [step] otherwise compiles it. */
    fun prepare() = session.prepareStablehlo(program)

    /**
     * One step on [inputs] (the step's data inputs on the device, in [CapturedStep.inputCount]
     * order; not consumed) with [scalars] (the optimizer's, for step `steps + 1` by default).
     * Returns the loss of the parameters the step started from. When [keep] returns false for it
     * the update is dropped and the parameters stay as they were (only without [donateParameters]).
     */
    fun step(
        inputs: List<PjrtBuffer>,
        scalars: FloatArray = device.scalars(steps + 1),
        keep: (Float) -> Boolean = { true },
    ): Float {
        require(inputs.size == step.inputCount) { "DeviceTrainer.step: ${inputs.size} inputs for a step that takes ${step.inputCount}" }
        val scalarBufs = scalars.map { session.bufferFromHostF32(floatArrayOf(it), emptyList()) }
        val outs = try {
            session.executeStablehlo(program, inputs + parameters + frozen + state + scalarBufs)
        } finally {
            scalarBufs.forEach { it.close() }
        }
        // The donated buffers were consumed by the call.
        state.forEach { it.close() }
        val n = parameters.size
        val updated = outs.subList(1, 1 + n)
        state = outs.subList(1 + n, outs.size)
        val loss = outs[0].use { it.toFloatArray(1)[0] }
        if (keep(loss)) {
            parameters.forEach { it.close() }
            parameters = updated
            steps++
        } else {
            check(!donateParameters) { "DeviceTrainer.step: the parameters were donated to the step, so its update cannot be dropped" }
            updated.forEach { it.close() }
        }
        return loss
    }

    /** The trained parameters copied to the host, by key. */
    fun parameterTensors(): Map<String, DTensor<Shape, F32>> =
        step.parameterKeys.withIndex().associate { (j, key) ->
            val dims = step.primal.params[step.inputCount + j].type.dims.toIntArray()
            key to DTensor<Shape, F32>(HostF32Storage(parameters[j].toFloatArray(dims.fold(1) { a, d -> a * d })), dims, F32)
        }

    override fun close() {
        (parameters + state).forEach { it.close() }
        parameters = emptyList()
        state = emptyList()
    }

    companion object {
        /** [model]'s trained parameters ([step]'s order) uploaded to [session] as f32. */
        fun uploadParameters(session: PjrtSession, step: CapturedStep, model: Trainable<*>): List<PjrtBuffer> =
            step.parameterTensors(model).take(step.parameterKeys.size).map { session.bufferFromHostF32(it.hostF32(), it.dims.toList()) }

        /** [model]'s frozen parameters ([step]'s order) uploaded to [session], bf16 ones as bf16. */
        fun uploadFrozen(session: PjrtSession, step: CapturedStep, model: Trainable<*>): List<PjrtBuffer> =
            step.parameterTensors(model).drop(step.parameterKeys.size).map { t ->
                when (val s = t.storage) {
                    is HostBf16Storage -> session.bufferFromHostBf16(s.data, t.dims.toList())
                    else -> session.bufferFromHostF32(t.hostF32(), t.dims.toList())
                }
            }

        /**
         * A trainer for [device] starting from [model]'s parameters, its frozen ones uploaded by
         * [uploadFrozen] (the caller closes [DeviceTrainer.frozen] after the trainer).
         */
        fun of(session: PjrtSession, device: DeviceOptimizerStep, model: Trainable<*>, donateParameters: Boolean = true): DeviceTrainer =
            DeviceTrainer(
                session, device,
                uploadParameters(session, device.step, model),
                uploadFrozen(session, device.step, model),
                donateParameters,
            )
    }
}
