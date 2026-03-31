from optimum.onnxruntime import ORTQuantizer, ORTModelForSequenceClassification


from optimum.onnxruntime.configuration import QuantizationConfig, AutoCalibrationConfig
from optimum.onnxruntime.quantization import QuantFormat, QuantizationMode, QuantType

from functools import partial
from transformers import AutoTokenizer

from optimum.onnxruntime.preprocessors import QuantizationPreprocessor

from optimum.onnxruntime.preprocessors.passes import (
    ExcludeGeLUNodes,
    ExcludeLayerNormNodes,
    ExcludeNodeAfter,
    ExcludeNodeFollowedBy,
)

def quantize(MODEL_PATH: str, OUTDIR_PATH: str):
    tokenizer = AutoTokenizer.from_pretrained("wallacelw/ModBERTBr")

    ort_model = ORTModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        export=True
    )

    ort_model.save_pretrained(f"{OUTDIR_PATH}/fp32")

    quantizer = ORTQuantizer.from_pretrained(ort_model)

    qconfig = QuantizationConfig(
        is_static=True,
        format=QuantFormat.QOperator,
        mode=QuantizationMode.IntegerOps,
        activations_dtype=QuantType.QUInt8,
        weights_dtype=QuantType.QInt8,
        per_channel=True,
        operators_to_quantize=["MatMul"],
    )

    def preprocess_function(examples, tokenizer):
        return tokenizer(examples['premise'], examples['hypothesis'], truncation=True, padding='max_length', max_length=128)


    calibration_dataset = quantizer.get_calibration_dataset(
        "nilc-nlp/assin2",
        preprocess_function=partial(preprocess_function, tokenizer=tokenizer),
        num_samples=200,
        dataset_split="train",
    )

    calibration_config = AutoCalibrationConfig.minmax(calibration_dataset)

    ranges = quantizer.fit(
        dataset=calibration_dataset,
        calibration_config=calibration_config,
        operators_to_quantize=qconfig.operators_to_quantize,
    )

    quantization_preprocessor = QuantizationPreprocessor()

    quantization_preprocessor.register_pass(ExcludeLayerNormNodes())
    quantization_preprocessor.register_pass(ExcludeGeLUNodes())
    quantization_preprocessor.register_pass(ExcludeNodeAfter("Add", "Add"))
    quantization_preprocessor.register_pass(ExcludeNodeAfter("Gather", "Add"))
    quantization_preprocessor.register_pass(ExcludeNodeFollowedBy("Add", "Softmax"))

    quantizer.quantize(
        save_dir=,
        calibratiof"{OUTDIR_PATH}/static"n_tensors_range=ranges,
        quantization_config=qconfig,
        preprocessor=quantization_preprocessor,
    )

    dynamic_config = QuantizationConfig(
        is_static=False,
        format=QuantFormat.QOperator,
        mode=QuantizationMode.IntegerOps,
        activations_dtype=QuantType.QUInt8,
        weights_dtype=QuantType.QInt8,
    )

    quantizer.quantize(
        save_dir=f"{OUTDIR_PATH}/dynamic",
        quantization_config=dynamic_config,
    )