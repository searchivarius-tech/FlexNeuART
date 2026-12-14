"""Adapters for the Hugging Face Hub and Cloudflare R2."""

import re
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
import shutil

import yaml

from flexneuart.config import DEFAULT_ENCODING
from flexneuart.version import __version__


R2_ENDPOINT = re.compile(r"https://[0-9a-f]{32}(?:\.(?:eu|fedramp))?\.r2\.cloudflarestorage\.com")


def split_card(card):
    if card.startswith("---\n"):
        header, body = re.split(r"(?m)^---[ \t]*\n", card[4:], maxsplit=1)
        return yaml.safe_load(header) or {}, body
    return {}, card


def dataset_readme(files, previous="", prepared="", readme_body=""):
    """Apply prepared card edits and keep the existing split declarations."""
    metadata, body = split_card(previous)
    edits, prepared_body = split_card(prepared)
    configs = {config["config_name"]: config for config in metadata.pop("configs", [])}
    published_configs = {file["configuration"] for file in files}
    for config in edits.pop("configs", []):
        name = config["config_name"]
        if name in configs:
            configs[name].update({key: value for key, value in config.items() if key != "data_files"})
        elif name in published_configs:
            configs[name] = {key: value for key, value in config.items() if key != "data_files"}
    metadata.update(edits)
    if readme_body.strip():
        body = readme_body
    elif prepared_body.strip():
        body = prepared_body
    for file in files:
        name, split = file["configuration"], file["split"]
        config = configs.setdefault(name, {"config_name": name, "data_files": []})
        existing = config.get("data_files", [])
        if not isinstance(existing, list) or any(not isinstance(item, dict) for item in existing):
            raise ValueError(f"Cannot merge non-explicit data_files for configuration {name!r}")
        config["data_files"] = [
            item for item in existing if item["split"] != split
        ] + [{"split": split, "path": file["file"]}]
    metadata["configs"] = list(configs.values())
    return "---\n" + yaml.safe_dump(metadata, sort_keys=False) + "---\n" + body


def push_hub(repo, files, directory, create, public, apply_prepared_card, readme_body):
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    api = HfApi()
    created = False
    try:
        head = api.dataset_info(repo).sha
    except RepositoryNotFoundError:
        if not create:
            raise
        api.create_repo(repo, repo_type="dataset", private=not public)
        head = api.dataset_info(repo).sha
        created = True

    previous = ""
    if not created:
        try:
            readme = api.hf_hub_download(repo, "README.md", repo_type="dataset", revision=head)
            with open(readme, encoding=DEFAULT_ENCODING) as stream:
                previous = stream.read()
        except EntryNotFoundError:
            pass
    prepared = (directory / "README.md").read_text(encoding=DEFAULT_ENCODING) if created or apply_prepared_card else ""
    operations = [CommitOperationAdd(file["file"], str(directory / file["file"])) for file in files]
    card = dataset_readme(files, previous, prepared, readme_body)
    operations.append(CommitOperationAdd("README.md", card.encode(DEFAULT_ENCODING)))
    result = api.create_commit(repo, operations=operations, repo_type="dataset",
                               commit_message="Publish FlexNeuART resources", parent_commit=head)
    return result.oid


def download_hub(storage):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(storage["repo"], storage["file"], repo_type="dataset",
                           revision=storage["revision"])


def r2_client(endpoint, profile):
    if not profile or not profile.strip():
        raise ValueError("Specify --aws-profile PROFILE for private R2 access")
    if not R2_ENDPOINT.fullmatch(endpoint):
        raise ValueError("Expected a Cloudflare R2 S3 endpoint without a bucket or trailing slash")

    # Load the SDK only for authenticated operations. Public downloads use
    # the registry URL and can run without an AWS profile or boto3 installed.
    import boto3
    from botocore.exceptions import ProfileNotFound

    try:
        session = boto3.Session(profile_name=profile)
    except ProfileNotFound as error:
        raise ValueError(f"AWS profile {profile!r} was not found. Check --aws-profile and your AWS configuration.") from error
    return session.client("s3", endpoint_url=endpoint, region_name="auto")


def validate_public_base_url(url):
    if not isinstance(url, str) or not url:
        raise ValueError("Missing public_base_url")
    # The registry stores a base to which we append an object key. Credentials,
    # a query, or a fragment would change how that combined URL is interpreted.
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.port == 0 or any(char.isspace() or ord(char) < 32 for char in url)
            or any(char in url for char in "\\?#")):
        raise ValueError("public_base_url must be an HTTPS base URL without credentials, query, or fragment")
    return url.rstrip("/")


def download_r2(file, target):
    base = validate_public_base_url(file.get("public_base_url"))
    # The key already includes any publishing prefix. Preserve its slashes and
    # escape characters such as spaces or # so they remain part of the object name.
    url = base + "/" + quote(file["key"], safe="/")
    request = Request(url, headers={"User-Agent": f"FlexNeuART/{__version__}"})
    with urlopen(request, timeout=60) as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
