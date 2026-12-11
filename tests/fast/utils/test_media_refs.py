"""Media references: how a dataset's media reaches SGLang as shared paths.

    chat messages ──collect_media_refs──▶ {"images": [p0, p1], "audios": [p2], "videos": [p3]}
         │                                           │
         │ path / file:// URL ─▶ as is               └─rollout_media_payload─▶ {"image_data": [...], ...}  (SGLang)
         │ data URL / bytes / PIL ─▶ written
         ▼   once under media_dir by content hash

The tests pin the order and duplicates of the references, that a path stays as written when it goes through a
symlink, that non-path sources are written once by content hash, the inline data URLs of --inline-media, and the
rejections.
"""

import base64
import io
import os
from pathlib import Path

import pytest
from PIL import Image
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

from miles.utils.args.runtime import OrchestratorConfig
from miles.utils.media_refs import (
    collect_media_refs,
    has_media,
    has_message_media,
    materialize_media_ref,
    materialize_message_media,
    media_identity,
    release_run_media,
    rollout_media_payload,
    run_media_dir,
    stored_media_refs,
)


def _png_bytes(color: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_refs_keep_conversation_order_across_messages_and_modalities(tmp_path):
    paths = {}
    for name in ("a.png", "b.png", "c.wav"):
        paths[name] = tmp_path / name
        paths[name].write_bytes(name.encode())
    messages = [
        {"role": "system", "content": "plain text is skipped"},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(paths["b.png"])},
                {"type": "audio", "audio": str(paths["c.wav"])},
                {"type": "text", "text": "and"},
                {"type": "image_url", "image_url": {"url": f"file://{paths['a.png']}"}},
            ],
        },
        {"role": "user", "content": [{"type": "input_image", "image": str(paths["b.png"])}]},
    ]

    multimodal_inputs = collect_media_refs(messages, media_dir=None)

    # A repeated image is a second reference: one reference per placeholder, never deduplicated.
    assert multimodal_inputs == {
        "images": [str(paths["b.png"]), str(paths["a.png"]), str(paths["b.png"])],
        "audios": [str(paths["c.wav"])],
    }
    assert rollout_media_payload(multimodal_inputs) == {
        "image_data": multimodal_inputs["images"],
        "audio_data": multimodal_inputs["audios"],
    }


def test_text_only_messages_have_no_media():
    multimodal_inputs = collect_media_refs(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], media_dir=None
    )

    assert multimodal_inputs is None
    assert not has_media(multimodal_inputs)
    assert rollout_media_payload(multimodal_inputs) == {}


@pytest.mark.parametrize(
    "make_source",
    [
        lambda data: data,
        lambda data: {"bytes": data, "path": "ignored.png"},
        lambda data: "data:image/png;base64," + base64.b64encode(data).decode(),
        lambda data: Image.open(io.BytesIO(data)),
    ],
    ids=["bytes", "hf_image_feature", "data_url", "pil"],
)
def test_non_path_sources_are_written_once_by_content_hash(tmp_path, make_source):
    data = _png_bytes("red")

    first = materialize_media_ref(make_source(data), media_dir=str(tmp_path))
    second = materialize_media_ref(make_source(data), media_dir=str(tmp_path))

    assert first == second
    assert Path(first).is_absolute() and Path(first).is_relative_to(tmp_path)
    assert Image.open(first).getpixel((0, 0)) == (255, 0, 0)


def test_a_path_through_a_symlink_stays_as_written(tmp_path):
    """This node may reach the shared disk through a symlink that the engine nodes do not have: a reference that
    followed it would name a path only this node can open."""
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "a.png").write_bytes(b"a")
    mount = tmp_path / "mount"
    mount.symlink_to(real_dir, target_is_directory=True)

    assert materialize_media_ref(str(mount / "a.png"), media_dir=None) == str(mount / "a.png")
    assert materialize_media_ref(b"b", media_dir=str(mount)).startswith(f"{mount}/")


def test_non_path_source_without_media_dir_is_rejected():
    with pytest.raises(ValueError, match="--shared-media-dir"):
        materialize_media_ref(_png_bytes("red"), media_dir=None)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        materialize_media_ref(str(tmp_path / "missing.png"), media_dir=None)


def test_remote_url_is_rejected_with_the_reason():
    """A URL is not a file, and 'file not found' would send the user looking for a path that never existed."""
    with pytest.raises(ValueError, match="Remote media URLs are not supported"):
        materialize_media_ref("https://example.com/a.png", media_dir=None)


def test_per_part_resize_options_are_rejected(tmp_path):
    """A reference keeps only the source: dropping min_pixels/max_pixels silently would change the pixels."""
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    messages = [{"role": "user", "content": [{"type": "image", "image": str(image), "max_pixels": 1024}]}]

    with pytest.raises(ValueError, match="max_pixels"):
        collect_media_refs(messages, media_dir=None)


def test_video_refs_reach_the_engine_payload(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")

    multimodal_inputs = collect_media_refs(
        [{"role": "user", "content": [{"type": "video", "video": str(video)}]}], media_dir=None
    )

    assert rollout_media_payload(multimodal_inputs) == {"video_data": [str(video)]}


def test_message_media_become_shared_paths_and_text_messages_stay_as_they_are(tmp_path):
    """The session server stores a conversation's media as shared paths: the same bytes always get the
    same path, so a conversation that resends its screenshots every turn resends the same references."""
    data_url = "data:image/png;base64," + base64.b64encode(_png_bytes("red")).decode()
    text = {"role": "system", "content": "be brief"}
    image_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
            {"type": "image", "image": data_url},
        ],
    }
    messages = [text, image_message]
    assert has_message_media(messages) and not has_message_media([text])

    out = materialize_message_media(messages, str(tmp_path))
    assert out[0] is text
    part_url, part_image = out[1]["content"][1:]
    assert part_url["image_url"]["detail"] == "high"
    assert part_url["image_url"]["url"] == part_image["image"]
    assert Path(part_image["image"]).read_bytes() == _png_bytes("red")
    assert image_message["content"][1]["image_url"]["url"] == data_url, "the input is not modified"
    assert materialize_message_media(out, str(tmp_path)) == out, "a stored path is its own reference"
    assert collect_media_refs(out, None) == {"images": [part_image["image"]] * 2}


def test_message_media_options_are_refused_before_anything_is_stored():
    data_url = "data:image/png;base64," + base64.b64encode(_png_bytes("red")).decode()
    part = {"type": "image_url", "image_url": {"url": data_url}, "max_pixels": 1024}
    with pytest.raises(ValueError, match="max_pixels"):
        materialize_message_media([{"role": "user", "content": [part]}], None)


@pytest.mark.parametrize(
    "fields",
    [{"video_url": {"max_frames": 2}}, {"video": None, "video_url": {"max_frames": 2}}],
    ids=["one-field", "beside-the-alias"],
)
def test_options_inside_any_source_object_are_refused(tmp_path, fields):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    part = {"type": "video_url"}
    for field, options in fields.items():
        part[field] = str(video) if options is None else {"url": str(video), **options}
    with pytest.raises(ValueError, match="max_frames"):
        materialize_message_media([{"role": "user", "content": [part]}], None)
    with pytest.raises(ValueError, match="max_frames"):
        collect_media_refs([{"role": "user", "content": [part]}], None)


def test_every_source_field_of_a_part_becomes_the_same_reference(tmp_path):
    data_url = "data:image/png;base64," + base64.b64encode(_png_bytes("red")).decode()
    part = {"type": "video_url", "video": data_url, "video_url": {"url": data_url}}
    (message,) = materialize_message_media([{"role": "user", "content": [part]}], str(tmp_path))
    (out,) = message["content"]
    assert out["video"] == out["video_url"]["url"] and out["video"].startswith(str(tmp_path))
    assert collect_media_refs([message], None) == {"videos": [out["video"]]}


def test_a_part_naming_two_different_media_is_refused(tmp_path):
    red, blue = ("data:image/png;base64," + base64.b64encode(_png_bytes(c)).decode() for c in ("red", "blue"))
    part = {"type": "image", "image": red, "image_url": {"url": blue}}
    with pytest.raises(ValueError, match="different media"):
        collect_media_refs([{"role": "user", "content": [part]}], str(tmp_path))


@pytest.mark.parametrize("inline", [False, True], ids=["shared", "inline"])
@pytest.mark.parametrize(
    "url", ["data:image/png;base64", "data:image/png;base64,", "data:image/png;base64,!!!!", "data:image/png,raw"]
)
def test_an_unreadable_data_url_is_refused(tmp_path, url, inline):
    with pytest.raises(ValueError, match="data URL|empty"):
        materialize_media_ref(url, media_dir=None if inline else str(tmp_path), inline=inline)
    assert not any(tmp_path.iterdir()), "nothing was written"


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "<image>", "content_hash": "x"}},
        {"type": "image_url", "image_url": {"url": "<image>"}, "modalities": "video"},
        {"type": "video_url", "video": "<image>", "video_url": {"url": "<image>", "max_tokens_per_frame": 32}},
    ],
    ids=["source-object", "part", "beside-the-alias"],
)
def test_any_field_besides_the_source_is_refused(tmp_path, part):
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    part = {k: (str(image) if v == "<image>" else v) for k, v in part.items()}
    part = {k: ({**v, "url": str(image)} if isinstance(v, dict) else v) for k, v in part.items()}
    with pytest.raises(ValueError, match="are not supported"):
        materialize_message_media([{"role": "user", "content": [part]}], None)


def test_an_image_url_keeps_its_detail(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    part = {"type": "image_url", "image_url": {"url": str(image), "detail": "high"}}
    assert collect_media_refs([{"role": "user", "content": [part]}], None) == {"images": [str(image)]}


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": "<image>", "detail": "auto"},
        {"type": "image", "text": None, "image": {"bytes": None, "path": "<image>", "max_pixels": None}},
    ],
    ids=["part-level-detail", "null-fields-of-a-parquet-row"],
)
def test_fields_that_carry_no_option_are_accepted(tmp_path, part):
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    part = {k: (str(image) if v == "<image>" else v) for k, v in part.items()}
    part = {k: ({**v, "path": str(image)} if isinstance(v, dict) else v) for k, v in part.items()}
    assert collect_media_refs([{"role": "user", "content": [part]}], None) == {"images": [str(image)]}


def test_a_line_wrapped_data_url_is_decoded(tmp_path):
    wrapped = base64.encodebytes(_png_bytes("red") * 8).decode()
    assert "\n" in wrapped
    ref = materialize_media_ref("data:image/png;base64," + wrapped, media_dir=str(tmp_path))
    assert Path(ref).read_bytes() == _png_bytes("red") * 8


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_a_file_that_cannot_be_read_is_refused(tmp_path):
    image = tmp_path / "locked.png"
    image.write_bytes(_png_bytes("red"))
    image.chmod(0)
    with pytest.raises(PermissionError):
        materialize_media_ref(str(image), media_dir=None)


def test_empty_media_are_refused(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    for source in (str(empty), b""):
        with pytest.raises(ValueError, match="empty"):
            materialize_media_ref(source, media_dir=str(tmp_path / "media"))


def test_message_media_without_a_shared_dir_are_refused():
    data_url = "data:image/png;base64," + base64.b64encode(_png_bytes("red")).decode()
    with pytest.raises(ValueError, match="--shared-media-dir"):
        materialize_message_media([{"role": "user", "content": [{"type": "image_url", "image_url": data_url}]}], None)


def _data_url(data: bytes, mime_type: str = "image/png") -> str:
    return f"data:{mime_type};base64," + base64.b64encode(data).decode()


@pytest.mark.parametrize(
    ("make_source", "mime_type"),
    [
        (lambda data, path: data, "application/octet-stream"),
        (lambda data, path: {"bytes": data, "path": "ignored.png"}, "application/octet-stream"),
        (lambda data, path: Image.open(io.BytesIO(data)), "image/png"),
        (lambda data, path: str(path), "image/png"),
        (lambda data, path: f"file://{path}", "image/png"),
        (lambda data, path: {"bytes": None, "path": str(path)}, "image/png"),
    ],
    ids=["bytes", "hf_image_feature", "pil", "path", "file_url", "hf_path_feature"],
)
def test_inline_media_carry_their_bytes_as_a_data_url(tmp_path, make_source, mime_type):
    data = _png_bytes("red")
    path = tmp_path / "a.png"
    path.write_bytes(data)
    media_dir = tmp_path / "media"

    ref = materialize_media_ref(make_source(data, path), media_dir=str(media_dir), inline=True)

    assert ref == _data_url(data, mime_type)
    assert not media_dir.exists(), "nothing is written"


def test_an_inline_data_url_passes_through_as_sent():
    url = _data_url(_png_bytes("red"), "image/x-anything")
    part = {"type": "image_url", "image_url": {"url": url, "detail": "low"}}

    (message,) = materialize_message_media([{"role": "user", "content": [part]}], None, inline=True)

    assert message["content"] == [part]
    assert collect_media_refs([message], None, inline=True) == {"images": [url]}


def test_an_inline_line_wrapped_data_url_reaches_the_engine_unwrapped():
    data = _png_bytes("red") * 8
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.encodebytes(data).decode()}}

    messages = [{"role": "user", "content": [part]}]

    (message,) = materialize_message_media(messages, None, inline=True)

    assert message["content"][0]["image_url"]["url"] == _data_url(data), "SGLang decodes with validate=True"
    assert collect_media_refs(messages, None, inline=True) == {"images": [_data_url(data)]}


def test_inline_sources_of_a_part_must_name_the_same_media():
    red, blue = _data_url(_png_bytes("red")), _data_url(_png_bytes("blue"))
    same = {"type": "video_url", "video": red, "video_url": {"url": red}}
    assert collect_media_refs([{"role": "user", "content": [same]}], None, inline=True) == {"videos": [red]}
    red_untyped = _data_url(_png_bytes("red"), "application/octet-stream")
    same_bytes = {"type": "image", "image": red, "image_url": {"url": red_untyped}}
    (message,) = materialize_message_media([{"role": "user", "content": [same_bytes]}], None, inline=True)
    assert message["content"] == [same_bytes], "each field keeps the URL it was sent with"
    different = {"type": "image", "image": red, "image_url": {"url": blue}}
    with pytest.raises(ValueError, match="different media"):
        collect_media_refs([{"role": "user", "content": [different]}], None, inline=True)


def test_inline_media_keep_the_shared_mode_rejections(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    for source in (str(empty), b""):
        with pytest.raises(ValueError, match="empty"):
            materialize_media_ref(source, media_dir=None, inline=True)
    with pytest.raises(FileNotFoundError):
        materialize_media_ref(str(tmp_path / "missing.png"), media_dir=None, inline=True)
    with pytest.raises(ValueError, match="Remote media URLs"):
        materialize_media_ref("https://example.com/a.png", media_dir=None, inline=True)
    part = {"type": "image_url", "image_url": {"url": _data_url(_png_bytes("red")), "max_pixels": 64}}
    with pytest.raises(ValueError, match="max_pixels"):
        materialize_message_media([{"role": "user", "content": [part]}], None, inline=True)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_an_inline_file_that_cannot_be_read_is_refused(tmp_path):
    image = tmp_path / "locked.png"
    image.write_bytes(_png_bytes("red"))
    image.chmod(0)
    with pytest.raises(PermissionError):
        materialize_media_ref(str(image), media_dir=None, inline=True)


@pytest.mark.parametrize("inline", [False, True], ids=["shared", "inline"])
def test_stored_refs_are_read_back_as_the_request_stored_them(tmp_path, inline):
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    parts = [
        {"type": "image", "image": str(image), "image_url": {"url": str(image)}},
        {"type": "audio", "audio": {"bytes": b"wav", "path": None}},
    ]
    stored = materialize_message_media([{"role": "user", "content": parts}], str(tmp_path / "media"), inline=inline)

    refs = stored_media_refs(stored)

    assert refs == collect_media_refs(stored, None, inline=inline)
    assert len(refs["images"]) == 1 and len(refs["audios"]) == 1


def test_a_stored_shared_file_gone_before_collection_is_refused(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(_png_bytes("red"))
    stored = materialize_message_media([{"role": "user", "content": [{"type": "image", "image": str(image)}]}], None)
    image.unlink()
    with pytest.raises(FileNotFoundError):
        stored_media_refs(stored)


def _driver_args(*argv: str) -> OrchestratorConfig:
    return OrchestratorConfig.slice_from(parse_fsdp_test_config(*argv))


def test_run_media_is_written_under_the_run_and_released_without_touching_shared_paths(tmp_path):
    shared = tmp_path / "dataset.png"
    shared.write_bytes(_png_bytes("red"))
    args = _driver_args("--shared-media-dir", str(tmp_path / "media"))

    written = materialize_media_ref(_png_bytes("blue"), run_media_dir(args))
    kept = materialize_media_ref(str(shared), run_media_dir(args))
    assert Path(written).is_relative_to(tmp_path / "media" / args.run_uuid)

    release_run_media(args)
    assert not Path(written).exists()
    assert Path(kept).is_file()


@pytest.mark.parametrize("flag", ["--save-debug-rollout-data", "--dump-details"])
def test_a_run_that_dumps_its_rollouts_keeps_their_media(tmp_path, flag: str):
    args = _driver_args("--shared-media-dir", str(tmp_path), flag, str(tmp_path / "dump-{rollout_id}"))
    written = materialize_media_ref(_png_bytes("blue"), run_media_dir(args))

    release_run_media(args)

    assert Path(written).is_file()


def test_runs_without_a_shared_media_dir_have_no_run_media():
    args = _driver_args()
    assert run_media_dir(args) is None
    release_run_media(args)


def test_a_media_identity_names_inline_bytes_whatever_their_header(tmp_path):
    red, blue = _png_bytes("red"), _png_bytes("blue")
    assert media_identity(_data_url(red)) == media_identity(_data_url(red, "application/octet-stream"))
    assert media_identity(_data_url(red)) != media_identity(_data_url(blue))
    assert media_identity(str(tmp_path / "a.png")) == str(tmp_path / "a.png")
