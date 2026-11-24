# Experiment plan

1. Confirm BYU GPU renewal and CUDA hardware availability.
1. Run a small upstream smoke experiment: data loading, loss, checkpoint reload, and generated audio. Verify which parameters train.
1. Measure throughput, memory, preprocessing time, and storage. Project total cost before a full run.
1. Choose smaller scratch training or teacher/student training using pilot evidence.
1. Build Pokka's own minimal generator incrementally using the frozen codec and upstream behavior as references.
1. Evaluate held-out text with ASR word error rate, listening samples, generation speed, and model size. Keep validation data separate and preserve baseline and failed-run results.

Log actual project effort as work happens. Keep recordings, datasets, credentials, weights, and run outputs out of Git.
