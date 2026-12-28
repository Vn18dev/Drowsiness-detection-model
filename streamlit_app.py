"""Streamlit interface for image and video drowsiness analysis."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from detection.pipeline import DrowsinessPipeline, FrameAnalysisResult


@st.cache_resource(show_spinner="Loading the detection models...")
def load_pipeline() -> DrowsinessPipeline:
    return DrowsinessPipeline()


def _signature(data: bytes, *options: int) -> tuple[str, ...]:
    return (hashlib.sha256(data).hexdigest(), *(str(option) for option in options))


def _person_rows(result: FrameAnalysisResult) -> list[dict[str, Any]]:
    return [
        {
            "Person": person.person_id,
            "Status": person.status_label,
            "Confidence": f"{person.drowsiness_confidence:.1%}",
            "Estimated age": person.predicted_age,
        }
        for person in result.persons
    ]


def _render_image_result(
    result: FrameAnalysisResult, original_frame: np.ndarray, source_name: str
) -> None:
    original_column, output_column = st.columns(2)
    with original_column:
        st.image(
            original_frame,
            channels="BGR",
            caption="Original image",
            width="stretch",
        )
    with output_column:
        st.image(
            result.annotated_frame,
            channels="BGR",
            caption="Annotated image",
            width="stretch",
        )

    metrics = st.columns(3)
    metrics[0].metric("People", result.summary.total_people)
    metrics[1].metric("Sleeping", result.summary.sleeping_count)
    metrics[2].metric("Awake", result.summary.awake_count)
    if result.summary.sleeping_ages:
        st.info(
            "Estimated ages of sleeping detections: "
            + ", ".join(str(age) for age in result.summary.sleeping_ages)
        )

    if result.persons:
        st.subheader("Person analysis")
        st.dataframe(_person_rows(result), hide_index=True, width="stretch")
    else:
        st.info("No people were detected in this image.")

    ok, encoded_image = cv2.imencode(".jpg", result.annotated_frame)
    if not ok:
        st.error("Could not encode the annotated image for download.")
        return

    stem = Path(source_name.replace("\\", "/")).stem or "image"
    image_column, report_column = st.columns(2)
    image_column.download_button(
        "Download annotated image",
        data=encoded_image.tobytes(),
        file_name=f"{stem}_analyzed.jpg",
        mime="image/jpeg",
        width="stretch",
    )
    report_column.download_button(
        "Download analysis report",
        data=json.dumps(
            {
                "source": source_name,
                "total_people": result.summary.total_people,
                "sleeping_count": result.summary.sleeping_count,
                "awake_count": result.summary.awake_count,
                "sleeping_ages": result.summary.sleeping_ages,
                "persons": [person.__dict__ for person in result.persons],
            },
            indent=2,
        ),
        file_name=f"{stem}_report.json",
        mime="application/json",
        width="stretch",
    )


def _process_video(
    video_bytes: bytes,
    filename: str,
    pipeline: DrowsinessPipeline,
    max_frames: int,
    process_every: int,
    progress: Any,
    preview: Any,
) -> tuple[bytes, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / f"input{Path(filename).suffix or '.mp4'}"
        output_path = Path(temp_dir) / "annotated.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError("Could not open this video. Try another supported file.")

        writer = None
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
        expected_frames = min(frame_count, max_frames) if frame_count > 0 else max_frames
        processed = 0
        analyzed = 0
        people_observations = 0
        sleeping_observations = 0
        awake_observations = 0
        frames_with_sleeping = 0
        max_people = 0
        max_sleeping = 0
        sleeping_ages: list[int] = []
        latest_result: FrameAnalysisResult | None = None

        try:
            while processed < max_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break

                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise IOError("Could not create the annotated video.")

                frame_number = processed + 1
                if latest_result is None or (frame_number - 1) % process_every == 0:
                    latest_result = pipeline.process_frame(frame)
                    analyzed += 1
                    summary = latest_result.summary
                    people_observations += summary.total_people
                    sleeping_observations += summary.sleeping_count
                    awake_observations += summary.awake_count
                    frames_with_sleeping += int(summary.sleeping_count > 0)
                    max_people = max(max_people, summary.total_people)
                    max_sleeping = max(max_sleeping, summary.sleeping_count)
                    sleeping_ages.extend(summary.sleeping_ages)
                    preview.image(
                        latest_result.annotated_frame,
                        channels="BGR",
                        caption=f"Analyzed frame {frame_number}",
                        width="stretch",
                    )

                writer.write(latest_result.annotated_frame)
                processed += 1
                progress.progress(
                    min(processed / max(expected_frames, 1), 1.0),
                    text=f"Processed {processed} of {expected_frames} frames",
                )
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if processed == 0 or not output_path.is_file():
            raise ValueError("No readable frames were found in this video.")

        report = {
            "source": filename,
            "frames_written": processed,
            "frames_analyzed": analyzed,
            "process_every_n_frames": process_every,
            "people_observations": people_observations,
            "sleeping_observations": sleeping_observations,
            "awake_observations": awake_observations,
            "frames_with_sleeping_detections": frames_with_sleeping,
            "peak_people_per_frame": max_people,
            "peak_sleeping_per_frame": max_sleeping,
            "sleeping_age_estimates": sleeping_ages,
        }
        return output_path.read_bytes(), report


def main() -> None:
    st.set_page_config(
        page_title="Drowsiness Detection",
        page_icon="😴",
        layout="wide",
    )
    st.title("Vehicle Drowsiness & Age Detection")
    st.write(
        "Upload an image or video to detect people, analyze possible drowsiness, "
        "and review annotated results."
    )
    st.warning(
        "This is a computer-vision demonstration, not a medical assessment or "
        "a substitute for driver-safety systems."
    )

    try:
        pipeline = load_pipeline()
    except Exception as exc:
        st.error(f"Could not load the detection pipeline: {exc}")
        st.stop()

    st.caption(
        f"Person detector: {pipeline.person_detector.backend} | "
        f"Drowsiness model: "
        f"{'trained CNN' if pipeline.drowsiness_classifier.has_trained_weights else 'heuristic fallback'} | "
        f"Age model: "
        f"{'trained CNN' if pipeline.age_estimator.has_trained_weights else 'heuristic fallback'}"
    )

    with st.sidebar:
        st.header("Video processing")
        max_frames = st.slider(
            "Maximum video frames",
            min_value=30,
            max_value=1200,
            value=300,
            step=30,
        )
        process_every = st.slider(
            "Analyze every N frames",
            min_value=1,
            max_value=10,
            value=max(
                1,
                int(pipeline.config.get("detection", {}).get("process_every_n_frames", 2)),
            ),
            step=1,
        )
        st.caption("Skipped frames reuse the last analyzed frame's annotations.")

    image_tab, video_tab = st.tabs(["Image analysis", "Video analysis"])

    with image_tab:
        image_file = st.file_uploader(
            "Choose an image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
            key="drowsiness_image_upload",
        )
        if image_file is not None:
            image_bytes = image_file.getvalue()
            signature = _signature(image_bytes)
            if st.button("Analyze image", type="primary"):
                try:
                    with Image.open(image_file) as image:
                        rgb_frame = np.asarray(image.convert("RGB"))
                    frame_bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                    with st.spinner("Analyzing image..."):
                        analysis = pipeline.process_frame(frame_bgr)
                    st.session_state["drowsiness_image_result"] = {
                        "signature": signature,
                        "original": frame_bgr,
                        "result": analysis,
                    }
                except (UnidentifiedImageError, OSError, cv2.error, ValueError) as exc:
                    st.error(f"Could not analyze this image: {exc}")
                except Exception as exc:
                    st.error(f"Image analysis failed: {exc}")

            stored = st.session_state.get("drowsiness_image_result")
            if stored and stored["signature"] == signature:
                _render_image_result(
                    stored["result"], stored["original"], image_file.name
                )

    with video_tab:
        video_file = st.file_uploader(
            "Choose a video",
            type=("mp4", "avi", "mov", "mkv", "webm"),
            key="drowsiness_video_upload",
        )
        if video_file is not None:
            video_bytes = video_file.getvalue()
            signature = _signature(video_bytes, max_frames, process_every)
            if st.button("Analyze video", type="primary"):
                progress = st.progress(0, text="Preparing video...")
                preview = st.empty()
                try:
                    with st.spinner("Analyzing video frames..."):
                        output_video, report = _process_video(
                            video_bytes,
                            video_file.name,
                            pipeline,
                            max_frames,
                            process_every,
                            progress,
                            preview,
                        )
                    st.session_state["drowsiness_video_result"] = {
                        "signature": signature,
                        "video": output_video,
                        "report": report,
                    }
                except Exception as exc:
                    st.error(f"Video analysis failed: {exc}")

            stored = st.session_state.get("drowsiness_video_result")
            if stored and stored["signature"] == signature:
                report = stored["report"]
                st.video(stored["video"])
                metrics = st.columns(4)
                metrics[0].metric("Frames written", report["frames_written"])
                metrics[1].metric("Frames analyzed", report["frames_analyzed"])
                metrics[2].metric("Sleeping observations", report["sleeping_observations"])
                metrics[3].metric("Frames with sleeping detections", report["frames_with_sleeping_detections"])
                st.caption(
                    "Person counts are summed across analyzed frames; one person "
                    "may appear in multiple frames."
                )

                video_stem = Path(video_file.name.replace("\\", "/")).stem or "video"
                video_column, report_column = st.columns(2)
                video_column.download_button(
                    "Download annotated video",
                    data=stored["video"],
                    file_name=f"{video_stem}_analyzed.mp4",
                    mime="video/mp4",
                    width="stretch",
                )
                report_column.download_button(
                    "Download analysis report",
                    data=json.dumps(report, indent=2),
                    file_name=f"{video_stem}_report.json",
                    mime="application/json",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
