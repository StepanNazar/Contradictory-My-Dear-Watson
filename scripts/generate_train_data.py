"""Generate counterfactual NLI premises using Azure AI Foundry and LangChain."""

from abc import ABC, abstractmethod
import argparse
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_azure_ai.chat_models import AzureAIOpenAIApiChatModel
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm


# --- AI Provider Registry and Factory ---


class AIProviderAdapter(ABC):
    """Abstract adapter for creating chat models from an AI provider."""

    @abstractmethod
    def create_chat_model(
        self,
        model_identifier: str,
        api_key: str,
        config: dict[str, Any] | None = None,
    ) -> BaseChatModel:
        """Instantiate and return a LangChain BaseChatModel."""
        pass


class AzureAIFoundryAdapter(AIProviderAdapter):
    """Adapter for Azure AI Foundry models using langchain-azure-ai."""

    def create_chat_model(
        self,
        model_identifier: str,
        api_key: str,
        config: dict[str, Any] | None = None,
    ) -> BaseChatModel:
        cfg = config or {}
        endpoint = cfg.get("endpoint") or cfg.get("base_url")
        project_endpoint = cfg.get("project_endpoint")

        kwargs: dict[str, Any] = {
            "model": model_identifier,
            "credential": api_key,
        }
        if project_endpoint:
            kwargs["project_endpoint"] = project_endpoint
        if endpoint:
            kwargs["endpoint"] = endpoint
        if "temperature" in cfg and cfg["temperature"] is not None:
            kwargs["temperature"] = cfg["temperature"]
        if "max_tokens" in cfg and cfg["max_tokens"] is not None:
            kwargs["max_tokens"] = cfg["max_tokens"]
        if "reasoning_effort" in cfg and cfg["reasoning_effort"] is not None:
            kwargs["reasoning_effort"] = cfg["reasoning_effort"]

        return AzureAIOpenAIApiChatModel(**kwargs)


# --- Dynamic Structured Output Schemas (3 variants based on given label) ---


class MissingNeutralAndContradiction(BaseModel):
    """Schema when Entailment (0) premise is provided."""

    neutral_premise: str
    contradiction_premise: str


class MissingEntailmentAndContradiction(BaseModel):
    """Schema when Neutral (1) premise is provided."""

    entailment_premise: str
    contradiction_premise: str


class MissingEntailmentAndNeutral(BaseModel):
    """Schema when Contradiction (2) premise is provided."""

    entailment_premise: str
    neutral_premise: str


LABEL_TO_NAME: dict[int, str] = {
    0: "Entailment",
    1: "Neutral",
    2: "Contradiction",
}

# Maps given_label -> (Pydantic Schema, {field_name: target_label})
SCHEMA_BY_GIVEN_LABEL: dict[int, tuple[type[BaseModel], dict[str, int]]] = {
    0: (
        MissingNeutralAndContradiction,
        {"neutral_premise": 1, "contradiction_premise": 2},
    ),
    1: (
        MissingEntailmentAndContradiction,
        {"entailment_premise": 0, "contradiction_premise": 2},
    ),
    2: (
        MissingEntailmentAndNeutral,
        {"entailment_premise": 0, "neutral_premise": 1},
    ),
}

SYSTEM_PROMPT = (
    "You are an AI assistant that generates NLI dataset. "
    "There are 3 types of premises, but you are provided with only one. "
    "For each message generate two more premises that are missing. "
    "They should be different from hypothesis and should not be substring of it "
    "or contain it as substring. Don't make them much longer than hypothesis."
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Language: {language}\n"
            "Hypothesis: {hypothesis}\n"
            "{given_class_name} premise: {premise}",
        ),
    ]
)


def build_chains_by_label(llm: BaseChatModel) -> dict[int, Any]:
    """Build 3 LCEL chains with dynamically bound structured output schemas."""
    chains = {}
    for given_label, (schema_cls, _) in SCHEMA_BY_GIVEN_LABEL.items():
        structured_llm = llm.with_structured_output(
            schema_cls,
            include_raw=True,
        )
        chains[given_label] = PROMPT_TEMPLATE | structured_llm
    return chains


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Generate missing NLI premises using Azure AI Foundry and LangChain."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=os.getenv("INPUT_CSV_PATH", "../data/processed/train_split.csv"),
        help="Path to the input CSV dataset.",
    )
    parser.add_argument(
        "--generated_out",
        type=str,
        default=os.getenv(
            "GENERATED_CSV_PATH", "../data/processed/train_split_generated.csv"
        ),
        help="Path to stream generated rows incrementally.",
    )
    parser.add_argument(
        "--merged_out",
        type=str,
        default=os.getenv(
            "MERGED_CSV_PATH",
            "../data/processed/train_split_augmented_with_generated.csv",
        ),
        help="Path to save the final merged dataset.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=int(os.getenv("START_IDX", "0")),
        help="0-based row index to start processing from (inclusive).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=int(os.getenv("END_IDX")) if os.getenv("END_IDX") else None,
        help="0-based row index to stop processing at (exclusive).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=int(os.getenv("ROW_LIMIT")) if os.getenv("ROW_LIMIT") else None,
        help="Maximum number of rows to process (e.g., first N rows).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=int(os.getenv("BATCH_SIZE", "16")),
        help="Number of rows per batch and disk flush cycle.",
    )
    parser.add_argument(
        "--max_concurrency",
        type=int,
        default=int(os.getenv("MAX_CONCURRENCY", "8")),
        help="Maximum concurrent requests within a batch.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("AZURE_FOUNDRY_MODEL", "gpt-6-luna"),
        help="Azure AI Foundry model deployment identifier.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("AZURE_FOUNDRY_TEMPERATURE", "0.7")),
        help="Sampling temperature.",
    )
    args = parser.parse_args()

    api_key = os.getenv("AZURE_FOUNDRY_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Set AZURE_FOUNDRY_API_KEY (or AZURE_OPENAI_API_KEY) in environment or .env file."
        )

    provider_config = {
        "endpoint": os.getenv("AZURE_FOUNDRY_ENDPOINT")
        or os.getenv("AZURE_OPENAI_ENDPOINT"),
        "project_endpoint": os.getenv("AZURE_FOUNDRY_PROJECT_ENDPOINT"),
        "temperature": args.temperature,
        "max_tokens": 500,
        "reasoning_effort": "none",
    }

    adapter = AzureAIFoundryAdapter()
    llm = adapter.create_chat_model(
        model_identifier=args.model,
        api_key=api_key,
        config=provider_config,
    )
    chains_by_label = build_chains_by_label(llm)

    input_path = Path(args.input)
    gen_out_path = Path(args.generated_out)
    merged_out_path = Path(args.merged_out)

    gen_out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    start_idx = max(0, args.start)
    if args.end is not None:
        end_idx = min(len(df), args.end)
    elif args.limit is not None:
        end_idx = min(len(df), start_idx + args.limit)
    else:
        end_idx = len(df)

    sub_df = df.iloc[start_idx:end_idx].copy()
    print(
        f"Loaded {len(df)} rows. Selected slice [{start_idx}:{end_idx}] ({len(sub_df)} rows)."
    )

    write_header = not gen_out_path.exists() or gen_out_path.stat().st_size == 0
    total_generated = 0
    total_errors = 0

    for chunk_start in tqdm(
        range(0, len(sub_df), args.batch_size), desc="Processing batches"
    ):
        chunk_df = sub_df.iloc[chunk_start : chunk_start + args.batch_size]

        # Group items by given_label so each group runs through its matching structured_output chain
        grouped_inputs: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        grouped_meta: dict[int, list[tuple[Any, pd.Series]]] = {0: [], 1: [], 2: []}

        for orig_idx, row in chunk_df.iterrows():
            given_label = int(row["label"])
            if given_label not in SCHEMA_BY_GIVEN_LABEL:
                total_errors += 1
                print(f"\n[Invalid label {given_label} at row {orig_idx}]")
                continue

            lang = row.get("language", row.get("lang", "English"))
            grouped_inputs[given_label].append(
                {
                    "language": lang,
                    "hypothesis": str(row["hypothesis"]),
                    "given_class_name": LABEL_TO_NAME[given_label],
                    "premise": str(row["premise"]),
                }
            )
            grouped_meta[given_label].append((orig_idx, row))

        new_rows = []

        for given_label, batch_inputs in grouped_inputs.items():
            if not batch_inputs:
                continue

            chain = chains_by_label[given_label]
            _, field_to_label = SCHEMA_BY_GIVEN_LABEL[given_label]

            responses = chain.batch(
                batch_inputs,
                config={"max_concurrency": args.max_concurrency},
                return_exceptions=True,
            )

            for (orig_idx, orig_row), resp in zip(grouped_meta[given_label], responses):
                if isinstance(resp, Exception):
                    total_errors += 1
                    print(f"\n[API error at row {orig_idx}]: {resp}")
                    continue

                if resp.get("parsing_error") is not None or resp.get("parsed") is None:
                    total_errors += 1
                    print(
                        f"\n[Parsing error at row {orig_idx}]: {resp.get('parsing_error')}"
                    )
                    continue

                parsed_obj: BaseModel = resp["parsed"]
                parsed_dict = parsed_obj.model_dump()

                for field_name, target_label in field_to_label.items():
                    generated_text = str(parsed_dict[field_name]).strip()
                    new_row = orig_row.to_dict()
                    new_row["premise"] = generated_text
                    new_row["label"] = target_label
                    new_rows.append(new_row)

        if new_rows:
            out_chunk_df = pd.DataFrame(new_rows)
            with open(gen_out_path, mode="a", encoding="utf-8", newline="") as f:
                out_chunk_df.to_csv(f, header=write_header, index=False)
                f.flush()
                os.fsync(f.fileno())
            write_header = False
            total_generated += len(new_rows)

    print(
        f"\nFinished! Generated rows: {total_generated}. Errors: {total_errors}."
    )
    print(f"Generated dataset saved to: {gen_out_path}")

    if gen_out_path.exists() and gen_out_path.stat().st_size > 0:
        generated_df = pd.read_csv(gen_out_path)
        augmented_df = pd.concat([df, generated_df], ignore_index=True)
        augmented_df.to_csv(merged_out_path, index=False)
        print(
            f"Merged dataset ({len(augmented_df)} rows) saved to: {merged_out_path}"
        )
    else:
        print("Generated file is empty; skipping merge.")


if __name__ == "__main__":
    main()
