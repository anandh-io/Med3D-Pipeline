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
4. Inspect the labels in the slice views and check the 3D reconstruction.
5. Open **Export**, choose **Scene**, select a destination and click **Apply**. Use a coded case ID such as `HN_001` to save `HN_001.mrb`. Studio requires the `HN_` prefix.

Choose **STLs** for individual 3D surfaces or **Dataset** for paired CT and label files. See the [dataset export guide](docs/DATASET_EXPORT.md) for the output layout.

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
