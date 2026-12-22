# Technical walkthrough and interview questions

## Walkthrough

1. `cli.py` validates settings and resolves local inputs. `bootstrap.py` injects one detector and recognizer per run. `BatchProcessor` commits finished source results to the report stream.
2. `YOLOPlateDetector` finds plate boxes. The application uses original BGR pixels and clips padded crops to frame bounds. The default OCR path allows one distinct alternate crop for weak evidence. OpenCV enhancement remains available in its diagnostic service.
3. PaddleOCR runs in a locked CPU environment. EasyOCR provides an in-process alternative through `PlateRecognizer`. The registration policy normalizes text, evaluates structure, and attaches review reasons.
4. Video samples frames in source order. IoU associates detections, consensus ranks the recent supported observations, and source-local deduplication suppresses qualified fragmented tracks.
5. Excel stores the consolidated evidence. The batch handles media errors separately from worker loss. The run summary records workbook publication, failures, and skipped work.

[Architecture diagrams and source files](../ARCHITECTURE.md)

## Interview questions

**Why keep YOLOv8l and use PaddleOCR?**  
The supplied detector is validated on the local development corpus at the approved settings. It finds geometry independently of registration reading. In the historical 50-image pilot, PaddleOCR yielded 25 end-to-end exact reads and EasyOCR's standard route yielded three on the same inputs. The measured pilot and the provider interface justify keeping PaddleOCR as the default and EasyOCR as an alternative.

**Why crop from the original frame?**  
Resizing for detection can remove character detail. The detector adapter maps its boxes into original pixels. The crop service slices those pixels and allows one different padding geometry when the evidence warrants it.

**What does preprocessing actually do in production?**  
The default registration path uses a native crop and a bounded retry on a distinct padded crop. Contrast and other enhancements live in the optional diagnostic service. This keeps the default path tied to the evaluated policy.

**How do you prevent the PaddleOCR process from contaminating the main environment?**  
The child runs Python in isolated mode and loads only the main process's ANPR package by its package file. Its own locked site-packages supply PaddleOCR, NumPy, and OpenCV. This also works with a non-editable application install.

**Why isn't confidence enough to accept a plate?**  
Confidence is provider output and can be high for incorrect text. In the matched 599-image evaluation, 32 of 134 selected reads at confidence at least 0.95 were wrong. Format plausibility also says nothing about legal issuance. The deployed policy keeps automatic acceptance disabled.

**How do you avoid duplicate records without losing true re-entries?**  
The tracker uses source-local IoU and elapsed media time. The suppressor buffers finalized visits and combines uncontested matching fragments within five seconds. The merged row keeps the strongest observed evidence, total support, and first and last timestamps. Overlapping or ambiguous matches and longer gaps preserve separate rows.

**What happens if OCR or the workbook fails?**  
Request identity, bounded replies, deadlines, and process-tree cleanup protect the worker boundary. A lost provider stops remaining work. Completed sources can still be published. Excel stages output before atomic replacement, and JSON only exposes worksheet row ranges for a published workbook.

**How does memory scale with video length?**  
Decoding and export are streamed. The application keeps the current frame's pixels, a short diagnostic history, and up to 32 lifetime candidate summaries per track. A bounded visit buffer retains evidence until publication. Finalized rows spool to disk, and OpenPyXL writes worksheets incrementally. Run-level source metadata grows with the number of inputs.

**What did the 95.08% F1 and the 46.08% OCR result measure?**  
F1 used one-to-one localization matches at IoU 0.50. OCR exact match used every one of the 599 development references, including detector misses. The results use the existing corpus. Independent labelled CCTV accuracy remains open.

**What is the production-readiness boundary?**  
The system supports supervised offline review with reproducible local environments and measured recovery behavior. It needs independently labelled field data, retention controls, and containment for native decoder and GPU stalls before unattended deployment.
