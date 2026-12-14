"""List R2 object keys recursively, one per line."""

import argparse
import os
import sys

from botocore.exceptions import BotoCoreError, ClientError

from flexneuart.config import DEFAULT_R2_BUCKET, DEFAULT_R2_ENDPOINT

from .storage import r2_client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aws-profile", required=True, help="named AWS profile for R2 credentials")
    parser.add_argument("--bucket", default=os.environ.get("R2_BUCKET") or DEFAULT_R2_BUCKET)
    parser.add_argument("--endpoint", default=os.environ.get("R2_ENDPOINT") or DEFAULT_R2_ENDPOINT)
    parser.add_argument("--prefix", default="", help="list only keys starting with this prefix")
    args = parser.parse_args(argv)

    try:
        client = r2_client(args.endpoint.rstrip("/"), args.aws_profile)
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=args.bucket, Prefix=args.prefix):
            for item in page.get("Contents", ()):
                print(item["Key"])
    except (ValueError, BotoCoreError, ClientError) as error:
        print(f"R2 listing failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
