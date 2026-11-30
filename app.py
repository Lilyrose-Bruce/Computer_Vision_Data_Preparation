
import streamlit as st
import os
import pandas as pd
import shutil

from pathlib import Path

from pipeline.augment import balance_dataset
from pipeline.split import split_dataset
from pipeline.standardize import standardize_dataset


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Computer Vision Data Prep",
    layout="wide"
)

st.title("📊 Computer Vision Data Cleaning & Preprocessing Suite")

st.markdown(
    """
    Prepare large computer vision datasets without uploading ZIP files.
    Select an existing dataset folder and process images directly
    from your local filesystem.
    """
)


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "raw_dir": None,
    "work_dir": None,
    "std_dir": None,
    "split_dir": None,
    "step": 0,
    "stats": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.header("Pipeline Configuration")

target_count = st.sidebar.number_input(
    "Augmentation target count (per class)",
    min_value=10,
    max_value=10000,
    value=500,
    step=50
)

st.sidebar.subheader("Dataset Split Ratios")

train_ratio = st.sidebar.slider(
    "Train Ratio",
    min_value=0.5,
    max_value=0.9,
    value=0.7,
    step=0.05
)

val_ratio = st.sidebar.slider(
    "Validation Ratio",
    min_value=0.05,
    max_value=0.3,
    value=0.2,
    step=0.05
)

test_ratio = round(1.0 - train_ratio - val_ratio, 2)

if test_ratio <= 0:
    st.sidebar.error("Train + Validation ratio must be less than 1.")
else:
    st.sidebar.info(f"Test Ratio: {test_ratio}")


# ============================================================
# CONSTANTS
# ============================================================

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def count_images(folder):
    """Count supported image files directly inside a folder."""

    if not os.path.isdir(folder):
        return 0

    return sum(
        1
        for entry in os.scandir(folder)
        if entry.is_file()
        and entry.name.lower().endswith(IMAGE_EXTENSIONS)
    )


def dataset_summary(root_dir):
    """Generate image counts for each class folder."""

    rows = []

    if not root_dir or not os.path.isdir(root_dir):
        return pd.DataFrame(
            columns=["Class Name", "Image Count"]
        )

    for entry in sorted(
        os.scandir(root_dir),
        key=lambda x: x.name.lower()
    ):

        if entry.is_dir():

            rows.append({
                "Class Name": entry.name,
                "Image Count": count_images(entry.path)
            })

    return pd.DataFrame(rows)


def validate_dataset(folder):
    """Validate the selected dataset folder."""

    if not folder:
        return False, "Please enter a dataset folder path."

    if not os.path.isdir(folder):
        return False, "The specified folder does not exist."

    df = dataset_summary(folder)

    if df.empty:
        return False, (
            "No class folders found. "
            "Your dataset should contain one subfolder per class."
        )

    total_images = df["Image Count"].sum()

    if total_images == 0:
        return False, (
            "No JPG, JPEG or PNG images were found "
            "inside the class folders."
        )

    return True, df


def initialize_workspace(dataset_path):
    """Create processing directories for the selected dataset."""

    parent_dir = os.path.dirname(dataset_path)
    dataset_name = os.path.basename(dataset_path)

    work_dir = os.path.join(
        parent_dir,
        f"{dataset_name}_processed"
    )

    st.session_state.raw_dir = dataset_path
    st.session_state.work_dir = work_dir

    st.session_state.std_dir = os.path.join(
        work_dir,
        "standardized"
    )

    st.session_state.split_dir = os.path.join(
        work_dir,
        "final_split"
    )

    st.session_state.step = 1
    st.session_state.stats = {}

    os.makedirs(work_dir, exist_ok=True)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Select & Inspect",
    "2. Standardize",
    "3. Balance & Augment",
    "4. Split & Export"
])


# ============================================================
# TAB 1 — SELECT & INSPECT
# ============================================================

with tab1:

    st.header("Step 1: Select Raw Dataset")

    st.write(
        """
        Enter the absolute path to your existing dataset folder.
        The application will access the images directly from your
        computer without uploading or extracting a ZIP file.
        """
    )


    dataset_path = st.text_input(
        "Dataset Folder Path",
        placeholder=(
            r"eg. C:\Documents\Projects\Data_Preparation\datasets\raw"
        )
    )

    if st.button(
        "Load and Analyze Dataset",
        type="primary"
    ):

        if not dataset_path.strip():

            st.error("Please enter a dataset folder path.")

        else:

            selected_path = os.path.normpath(
                os.path.abspath(dataset_path.strip())
            )

            valid, result = validate_dataset(selected_path)

            if not valid:

                st.error(result)

            else:

                if selected_path != st.session_state.raw_dir:

                    initialize_workspace(selected_path)

                st.success("Dataset loaded successfully!")

    # Display dataset information

    if st.session_state.raw_dir:

        df_raw = dataset_summary(
            st.session_state.raw_dir
        )

        st.subheader("Raw Dataset Overview")

        st.write(
            f"**Dataset Location:** "
            f"`{st.session_state.raw_dir}`"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Images",
                f"{df_raw['Image Count'].sum():,}"
            )

        with col2:
            st.metric(
                "Number of Classes",
                len(df_raw)
            )

        st.dataframe(
            df_raw,
            use_container_width=True
        )

        if not df_raw.empty:

            st.subheader("Class Distribution")

            st.bar_chart(
                df_raw.set_index("Class Name")
            )

        st.success(
            "Your dataset is ready for preprocessing."
        )


# ============================================================
# TAB 2 — Standardize (with live log output)
# ============================================================
with tab2:
    st.header("Step 2: Standardize Filenames")
    st.write("Renames every image to `classname_0001.ext` and records a mapping CSV.")

    if st.session_state.step < 1:
        st.info("Upload a dataset first (Tab 1).")
    else:
        run_btn = st.button("Run Standardization", type="primary")

        # Persistent output area — reserved BEFORE the run so it stays visible
        st.subheader("Standardization Output")
        log_box = st.empty()          # for the live scrolling log

        if run_btn:
            # Clear previous run
            if os.path.exists(st.session_state.std_dir):
                shutil.rmtree(st.session_state.std_dir)

            # Collect log lines; flush to the UI in batches
            log_lines = []
            MAX_DISPLAY_LINES = 400   # keeps DOM light for huge datasets

            def render_log():
                shown = log_lines[-MAX_DISPLAY_LINES:]
                if len(log_lines) > MAX_DISPLAY_LINES:
                    header = f"... ({len(log_lines) - MAX_DISPLAY_LINES} earlier lines hidden)\n"
                else:
                    header = ""
                log_box.code(header + "\n".join(shown), language="bash")

            def log_callback(msg):
                log_lines.append(msg)
                # Throttle: only re-render every 25 lines to avoid UI lag
                if len(log_lines) % 25 == 0 or msg.startswith("="):
                    render_log()

            with st.spinner("Standardizing..."):
                stats = standardize_dataset(
                    st.session_state.raw_dir,
                    st.session_state.std_dir,
                    log_callback=log_callback,
                )
                st.session_state.stats["standardize"] = stats
                st.session_state.step = 2

            render_log()                # final flush
            st.success("Standardization complete!")

        elif os.path.isdir(st.session_state.std_dir) and st.session_state.step >= 2:
            # If already run previously, show a compact hint + last summary
            st.caption("Standardization already completed. "
                       "Re-run to regenerate with a fresh log.")
            if "standardize" in st.session_state.stats:
                s = st.session_state.stats["standardize"]
                log_box.code(
                    f"Classes: {len(s['classes'])}\n"
                    f"Images : {s['total_images']}\n"
                    f"Renamed: {s['renamed']}",
                    language="bash",
                )

        # ---- Post-run inspection & downloads ----
        if os.path.isdir(st.session_state.std_dir) and st.session_state.step >= 2:
            df_std = dataset_summary(st.session_state.std_dir)
            st.subheader("Standardized Dataset")
            st.dataframe(df_std, use_container_width=True)
            if not df_std.empty:
                st.bar_chart(df_std.set_index("Class Name"))

            mapping_files = [
                f for f in os.listdir(st.session_state.std_dir)
                if f.startswith("filename_mapping") and f.endswith(".csv")
            ]
            for mf in mapping_files:
                with open(os.path.join(st.session_state.std_dir, mf), "rb") as fh:
                    st.download_button(
                        f"Download {mf}",
                        fh.read(),
                        file_name=mf,
                        mime="text/csv",
                    )

# ============================================================
# TAB 3 — BALANCE & AUGMENT
# ============================================================

with tab3:

    st.header("Step 3: Balance & Augment")

    st.write(
        f"""
        Target: **{target_count:,} images per class.**

        Classes already above the target count will remain untouched.
        """
    )

    if st.session_state.step < 2:

        st.info(
            "Complete standardization first (Tab 2)."
        )

    else:

        df_std = dataset_summary(
            st.session_state.std_dir
        )

        if not df_std.empty:

            df_preview = df_std.copy()

            df_preview["Needs Augmentation"] = (
                df_preview["Image Count"] < target_count
            )

            st.subheader("Augmentation Preview")

            st.dataframe(
                df_preview,
                use_container_width=True
            )

        if st.button(
            "Run Augmentation",
            type="primary"
        ):

            with st.spinner(
                "Augmenting images. This may take some time..."
            ):

                stats = balance_dataset(
                    st.session_state.std_dir,
                    target_count
                )

                st.session_state.stats["augment"] = stats

                st.session_state.step = 3

            st.success("Augmentation complete!")

        if st.session_state.step >= 3:

            df_after = dataset_summary(
                st.session_state.std_dir
            )

            st.subheader("Post-Augmentation Counts")

            st.dataframe(
                df_after,
                use_container_width=True
            )

            if not df_after.empty:

                st.bar_chart(
                    df_after.set_index("Class Name")
                )


# ============================================================
# TAB 4 — SPLIT & EXPORT
# ============================================================

with tab4:

    st.header("Step 4: Split & Export")

    if st.session_state.step < 3:

        st.info(
            "Complete augmentation first (Tab 3)."
        )

    else:

        st.write(
            f"""
            Dataset split configuration:

            - Training: **{train_ratio:.0%}**
            - Validation: **{val_ratio:.0%}**
            - Testing: **{test_ratio:.0%}**
            """
        )

        if st.button(
            "Run Dataset Split",
            type="primary"
        ):

            if test_ratio <= 0:

                st.error(
                    "The test ratio must be greater than zero."
                )

            else:

                with st.spinner(
                    "Splitting dataset. Please wait..."
                ):

                    if os.path.exists(
                        st.session_state.split_dir
                    ):

                        shutil.rmtree(
                            st.session_state.split_dir
                        )

                    os.makedirs(
                        os.path.join(
                            st.session_state.split_dir,
                            "images"
                        ),
                        exist_ok=True
                    )

                    split_dataset(
                        raw_dir=st.session_state.std_dir,
                        output_dir=st.session_state.split_dir,
                        train_ratio=train_ratio,
                        val_ratio=val_ratio,
                        test_ratio=test_ratio
                    )

                    st.session_state.step = 4

                st.success(
                    "Dataset splitting complete!"
                )

        if st.session_state.step >= 4:

            split_root = os.path.join(
                st.session_state.split_dir,
                "images"
            )

            if os.path.isdir(split_root):

                st.subheader("Final Dataset Overview")

                total_split_images = 0

                for split in ("train", "val", "test"):

                    split_path = os.path.join(
                        split_root,
                        split
                    )

                    if os.path.isdir(split_path):

                        df_split = dataset_summary(
                            split_path
                        )

                        total = df_split[
                            "Image Count"
                        ].sum()

                        total_split_images += total

                        st.markdown(
                            f"### {split.upper()}"
                        )

                        st.metric(
                            f"{split.title()} Images",
                            f"{total:,}"
                        )

                        st.dataframe(
                            df_split,
                            use_container_width=True
                        )

                st.divider()

                st.subheader("Processing Complete")

                st.metric(
                    "Total Split Images",
                    f"{total_split_images:,}"
                )

                st.write(
                    "**Output Directory:**"
                )

                st.code(
                    st.session_state.split_dir
                )

                st.success(
                    """
                    Your processed dataset has been saved locally.
                    You can access it directly through Windows File Explorer.
                    """
                )

                st.info(
                    "No large ZIP file was created or transferred "
                    "through the browser."
                )
