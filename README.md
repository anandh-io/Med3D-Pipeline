# Med3D Suite

Med3D Suite brings two extensions to [3D Slicer](https://www.slicer.org/) for preparing head and neck CT research datasets. Start with a CT scan in **Med3D Pipeline**, then open the resulting scene in **Med3D Studio** to review and correct the labels.

| Extension | What it helps you do |
| --- | --- |
| **Med3D Pipeline** | Segment anatomical structures, inspect a 3D reconstruction and export a Slicer scene, STL surfaces or CT and label files for training. |
| **Med3D Studio** | Review one slice at a time, correct labels with Paint and Erase, and track review progress and time spent on each slice. |

## Install in 3D Slicer

1. Install [3D Slicer](https://download.slicer.org/). This workflow has been tested with Slicer 5.12.4 on Windows.
2. Download [Med3D Pipeline](https://gen3dmodel.onrender.com/extension/download) and [Med3D Studio](https://gen3dmodel.onrender.com/monitor/extension/download). Pipeline prompts for the download username and password supplied by your project administrator. Studio uses a personal access token when you sign in.
3. Extract each ZIP to a permanent folder. In Slicer, open **Edit → Application Settings → Modules → Additional module paths**.
4. Add the two folders that directly contain `Med3DPipeline.py` and `Med3DStudio.py`. Keep each module’s `Resources` folder beside its Python file. Remove older entries for these extensions when upgrading.
5. Restart Slicer. Find either extension in the module selector under **Segmentation**.

Earlier hosted packages use the names **Gen3DModel** and **Gen3DMonitor**. If your download uses those names, select the folders containing the matching Python files. Keep the filenames unchanged.

## Generate a segmentation with Med3D Pipeline

Pipeline combines existing AI models with custom processing scripts. **TotalSegmentator** identifies organs, vessels and other anatomical structures. **MOOSE** provides skeletal labels such as individual vertebrae and ribs. Our scripts refine the body contour, identify air, and resolve overlapping predictions so each voxel has a single label in the exported training mask.

1. Import the CT series through Slicer’s **DICOM** module and load it into the scene.
2. Open **Med3D Pipeline**. Select **Check deps** and install any missing dependencies. The first run may also download model weights.
3. Choose **Segmentation / 3D model**, select the CT and the tasks you need, then click **Apply**.
4. Inspect the labels in the slice views. Click **Show 3D** to build the surface preview when needed. STL export also builds surfaces automatically.
5. Open **Export**, choose **Scene**, select a destination and click **Apply**. Use a coded case ID such as `HN_001` to save `HN_001.mrb`. Studio requires the `HN_` prefix.

Choose **STLs** for individual 3D surfaces or **Dataset** for paired CT and label files. See the [dataset export guide](docs/DATASET_EXPORT.md) for the output layout.

### Processing options

Pipeline can run up to two independent predictions on a compatible NVIDIA GPU. It checks free GPU and system memory first. Set the environment variable **MED3D_GPU_WORKERS=1** before starting Slicer to run one prediction at a time. CPU inference remains available without CUDA. MOOSE runs separately. While another model runs, the pipeline can check completed outputs and assemble label masks. Final ownership still follows the configured priority order. Slicer reads back the stored labels for verification.

Open **Advanced settings → Inference** to choose how to run the models.

| Option | Default | Effect |
| --- | --- | --- |
| CT Cropped | On | Shares a cropped CT between compatible TotalSegmentator tasks and the Support model. Outer Body, MOOSE and standalone Air use the full CT. |
| CPU | Off | Forces CPU inference for all models when selected. Leave it off to use an available GPU. |
| Reference labels | Off | Adds **Support** and **Lips** to the main segmentation tree for inspection. Neither reference changes the training label map or STL selection. |

The crop retains all slices, original voxel spacing and a 30 mm margin around Body and any dense voxels outside the shell, excluding identified bed support. It expands to include unexpected tissue and uses the full CT if the shell is unreliable or less than 10% of the area would be saved. Predictions are checked and returned to the original CT grid. If an output is empty, fails the geometry or label checks, or touches an artificial edge, that model retries on the full CT.

Cropping changes the context each model sees. Compare contours with full-volume results on representative scans before routine use, particularly for small and paired structures. A matching grid alone cannot establish contour equivalence.

### Auto-v2 skin contour

Rerun **Body** to apply the contour fit. After opening and joint smoothing, Auto-v2 checks short peaks and dents against nearby CT sections. It can trim a weak edge or a thin external layer separated by air within 3 mm. It can recover one missing voxel when the original body and CT both support it. The inward skin layer is then built on the selected CT grid. An Air-only rerun keeps the saved contour.

For a scan with a repeating immobilisation mask pattern, try **Advanced settings → Body settings → Mask smoothing (mm)** at **2.5** with **Auto-v2** selected. Run **Body** alone and inspect the result before continuing. The default **0** leaves this extra step off. Higher values up to 4 smooth broader ripples. The value controls the smoothing scale, not the skin thickness. This step changes the segmentation before the one-voxel skin is extracted. The CT stays unchanged. Use the same settings when continuing other tasks.

Review the result in all three planes, especially where an immobilisation mask touches the skin. The fit cannot reliably separate materials in direct contact. Some steps remain visible at the original slice spacing.

### Optional Support model (HaN-Seg CT) for head and neck research

Use the [MIC-DKFZ model](https://huggingface.co/MIC-DKFZ/nnUNet_hanseg-ct) under its **CC BY-NC 4.0** licence. The model weights have separate terms from the suite code. Cite nnU-Net and the [HaN-Seg dataset](https://doi.org/10.1002/mp.16197) in research using these predictions.

1. Use the API built from this revision. Reload Pipeline and click **Check deps**. Select **Support model (optional)**. Choose **Use NVIDIA GPU** for a compatible NVIDIA driver, or leave it unchecked for CPU. Click **Install**. On a fresh Windows workstation the installer downloads a private Python 3.13 runtime, packages and the pinned weights under `%USERPROFILE%/.med3d`. The GPU download is several GB. You do not need a separate Python installation or a source checkout. Check deps verifies the installed worker and weights locally.
2. Select **Body**, **Tissues** and **Air + Trachea**. Tissues runs the Support model by default, even when the reference labels are hidden. **Reset defaults** restores these inference settings. If you skip Tissues, the worker does not run.
3. The worker runs locally and can overlap with the general TotalSegmentator task when resources allow. GPU inference uses system RAM to combine overlapping predictions. The popup counts completed patches and estimates the time left for that pass. Restoring labels and later tasks take additional time. **CPU** requests CPU for this model too. The worker falls back to CPU if CUDA is unavailable or runs out of memory.
4. Review all contours and patient sides on the original CT before use. Check the parotids, carotid bifurcations, cochleae and optic chiasm carefully. The oral cavity is a composite region and cannot isolate the tongue or define a uniform simulation material. The segmentation node records decisions under `SolidBody.HaNSegReview`.
5. Use a **new dataset folder** for exports without Lips. IDs 1–32 stay reserved. IDs 33–37 are Glottis, Larynx_SG, Pituitary, BuccalMucosa and Cavity_Oral. Older datasets with Lips keep their existing IDs and cannot be mixed with the new mapping. Check `dataset.json` for the exact mapping.

**Carotid arteries.** Bone combines the common and internal carotid predictions on each side. With the Support model enabled, **Tissues** also adds the same-side HaN-Seg prediction. The two outputs are `CarotidArtery_L` and `CarotidArtery_R`. Jugular veins stay separate. The pipeline keeps disconnected vessel fragments and leaves gaps open for review. Final voxel ownership still applies.

To update an older scene, save a backup, rerun **Tissues** with the Support model enabled and confirm replacement of the generated segments. Use a new training dataset folder for the merged labels. Review the bifurcation, gaps and vessel width on CT. The console and `SolidBody.HaNSegReview` report continuity, volume and the range of equivalent diameters calculated from axial areas. This estimate is sensitive to vessel angle and branching. The original model masks are stored in `SolidBody.CarotidSources` on the segmentation node for review.

Parotids retain the original prediction when the masks have Dice below 0.5. This threshold is a review rule and requires validation on your data. Existing manual cochlea and optic chiasm segments are preserved. The normal Tissues replacement confirmation still applies to generated structures.

### Virtual closure of the nostrils and mouth

Select **Body**, **Tissues** and **Air + Trachea** together. Leave **Inner skin** at one voxel with the default Air clearance. At the Air checkpoint, Continue checks the nostrils and mouth independently. The pipeline reuses the Support model prediction and leaves the original CT unchanged.

To see the reference masks, enable **Reference labels** before clicking **Apply**. Under **Editor → Results / Data hierarchy**, expand the main segmentation and use the eye beside **Support** or **Lips**. Support comes from the Body step. Lips shows the raw prediction from Tissues, including any stray fragments. The closure check ignores small disconnected outliers when the main prediction is clear. Both references stay out of the training labels. An Air-only rerun can reuse saved reference masks without repeating Tissues.

- **Nostrils** — The pipeline searches just above the upper lip for two separate openings. It checks the shape of the rim and follows low-density air across neighbouring sections, looking from the front and, when necessary, from below. Each entrance gets its own virtual Body surface. The tissue between them stays in place.
- **Mouth** — A clear gap between supported lip margins can receive a virtual Body surface. A shallow crease or uncertain lip prediction is left alone.
- **Air** — Newly enclosed air that meets the HU and height settings joins the existing **Air** segment. The virtual surfaces belong to Body. Selecting Air alone reuses the saved boundary without changing Body.

Check the completion message for skipped regions. A single uncertain nostril prevents closure of the pair. Protected Body, oblique images, incompatible clearance settings and conflicts with other labels also prevent automatic edits. The check is confined to the face and leaves the ears and neck alone. Review the axial, coronal and sagittal views before measuring volumes. A virtual closure is a modelling assumption. Distinguish it from measured tissue when assigning simulation materials.

The segmentation stores review decisions in **SolidBody.HaNSegReview** and the generated masks in **SolidBody.MouthClosure** and **SolidBody.NasalClosure** when applied. Exported dataset.json records the virtual surfaces under **med3dpipeline.patients[case]** as **mouthClosure** and **nasalClosure**. The **boundsKJI** pairs give half-open ranges on the original CT grid. Decode **virtualBodyBits** with base64, zlib and NumPy unpackbits in that order and reshape in KJI order to the local box, dropping any padding bits. These masks record the generated surfaces before subsequent manual edits.

## Review and correct with Med3D Studio

1. Enter your operator token, select **Verify** if prompted, then **Login**.
2. Select **Import Scene** and open the `HN_*.mrb` file from Pipeline. Choose **Get Started** for a new review or **Continue** to resume.
3. Use **Prev**, **Next** or the slice number to navigate. Search for a label, click its eye to toggle visibility or click its color swatch to change its color.
4. Select **Start Slice** to begin timing. The Red axial view stays on the working slice while you paint or erase. You can zoom, pan and consult the other views. Select **Stop Slice** before moving on.
5. Click **Save** and then **Logout** when finished. To resume later, open the saved working copy, such as `HN_001_monitoring.mrb`. It contains the edits and review history. The original scene stays unchanged.

## Host your own service

Both extensions download code from the configured server and run it inside Slicer. Use a server you trust. CT processing runs on the workstation. Studio sends operator sessions and review metadata, including case IDs and slice timings, to the configured service.

1. Fork this repository. On Render, create a **Blueprint** from the repository root using [render.yaml](render.yaml). One deployment serves both extensions.
2. Configure the following environment variables in your hosting dashboard. Keep credentials out of Git.

   | Variable | Value |
   | --- | --- |
   | `MED3DPIPELINE_PUBLIC_URL` | Your service’s HTTPS address, for example `https://your-service.onrender.com`. |
   | `MED3DPIPELINE_DOWNLOAD_USERNAME` | Username for the Pipeline ZIP download. |
   | `SOLIDBODY_API_TOKEN` | A private value used as the Pipeline ZIP password. |
   | `MONGODB_URI` | MongoDB connection string for Studio sign-in, sessions and review metadata. |
   | `MONGODB_DATABASE` | Database containing your team’s operator records. |

3. For Studio, create one record per operator in the `team_credentials` collection. Set `user_name`, `team_name`, `role` (`Segmentor`) and a unique private `access_key`. Give each operator their own key.
4. Deploy and open `/health` on your domain. Check that the response includes `"status": "ok"`.
5. Download both ZIPs **from your own domain** using `/extension/download` and `/monitor/extension/download`. Follow the installation steps above. Each ZIP embeds your server address, so download and reinstall both packages if that address changes.

## License

Med3D Suite is open source under the MIT License. Third-party software and model weights remain subject to their own license terms.
