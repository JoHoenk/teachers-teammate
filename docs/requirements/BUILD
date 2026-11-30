"""TRLC requirements targets for documentation use cases."""

load("@trlc//:trlc.bzl", "trlc_requirements", "trlc_requirements_test", "trlc_rst", "trlc_specification")

exports_files([
    "evaluation_tools.trlc",
    "qualification_model.rsl",
    "rules.trlc",
    "use_cases.trlc",
])

# Every TRLC file of this folder, for the test that holds each use_case tag to a UseCase.
filegroup(
    name = "trlc_files",
    srcs = glob(["*.trlc"]),
    visibility = [
        "//docs:__pkg__",
        "//tests:__pkg__",
    ],
)

trlc_specification(
    name = "qualification_spec",
    srcs = ["qualification_model.rsl"],
)

trlc_requirements(
    name = "use_cases",
    srcs = ["use_cases.trlc"],
    spec = [":qualification_spec"],
)

# The product's rules: what the app promises whether or not a use case is read.
trlc_requirements(
    name = "rules",
    srcs = ["rules.trlc"],
    spec = [":qualification_spec"],
)

# The use cases of the evaluation tools in tools/: they pick the models the app offers.
trlc_requirements(
    name = "evaluation_use_cases",
    srcs = ["evaluation_tools.trlc"],
    spec = [":qualification_spec"],
)

# trlc locks cvc5 and pyvcg for Python 3.9 - 3.12 only; the repository is on 3.14.
trlc_requirements_test(
    name = "use_cases_validate",
    python_version = "3.12",
    reqs = [":use_cases"],
)

trlc_requirements_test(
    name = "rules_validate",
    python_version = "3.12",
    reqs = [":rules"],
)

trlc_requirements_test(
    name = "evaluation_use_cases_validate",
    python_version = "3.12",
    reqs = [":evaluation_use_cases"],
)

trlc_rst(
    name = "rules_rst",
    reqs = [":rules"],
    title = "Product Rules",
    visibility = ["//docs:__pkg__"],
)

trlc_rst(
    name = "use_cases_rst",
    reqs = [":use_cases"],
    title = "Functional Requirements",
    visibility = ["//docs:__pkg__"],
)
