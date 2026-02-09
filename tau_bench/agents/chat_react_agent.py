# Copyright Sierra

import ast
import json
from pathlib import Path
from litellm import completion

from tau_bench.agents.base import Agent
from tau_bench.envs.base import Env
from tau_bench.types import (
    Action,
    SolveResult,
    RESPOND_ACTION_NAME,
    RESPOND_ACTION_FIELD_NAME,
)
from typing import Optional, List, Dict, Any, Tuple
import re


from typing import Tuple

START_TAG = "[BEGIN FINAL RESPONSE]"
END_TAG = "[END FINAL RESPONSE]"
END_RESPONSE_TAG = "<|end|>"

MAX_SELF_GENERATED_HINTS = 3

LLAMA_REASONING_PREFIX = "Lets think step by step"


def ensure_reasoning_prefix_block(text: str, prefix: str) -> str:
    """Ensure the first <think> block begins with the desired prefix."""

    if not text:
        return text

    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return text

    inner = match.group(1).strip()
    if inner.startswith(prefix):
        return text

    new_inner_lines = [prefix]
    if inner:
        new_inner_lines.append(inner)
    replacement = "\n" + "\n".join(new_inner_lines) + "\n"

    start, end = match.span(1)
    return text[:start] + replacement + text[end:]


def _content_from_reasoning_only(reasoning_content: str) -> Optional[str]:
    """Build a think/action block when only reasoning_content is populated."""

    if not reasoning_content:
        return None

    action_match = re.search(
        r"<action>(.*?)</action>", reasoning_content, flags=re.DOTALL | re.IGNORECASE
    )
    if not action_match:
        return None

    think_text = reasoning_content[: action_match.start()].strip()
    action_body = action_match.group(1).strip()

    action_block = f"<action>\n{action_body}\n</action>"
    if think_text:
        return f"<think>\n{think_text}\n</think>\n{action_block}"
    else:
        print('no think')
    return action_block

def split_reasoning_and_action(s: str) -> Tuple[str, str]:
    """Return (reasoning_wrapped, action_wrapped) from a single string.
    reasoning_wrapped -> '<think>\\n{reasoning}\\n</think>' or '' if none
    action_wrapped    -> '\\n\\n<action>\\n{content}\\n</action>'
    """
    txt = s.strip()

    # Locate tags
    i = txt.find(START_TAG)
    j = txt.find(END_TAG, i + len(START_TAG)) if i != -1 else -1

    if i != -1 and j != -1:
        reasoning = txt[:i].strip()
        content = txt[i + len(START_TAG):j].strip()
    else:
        reasoning = ""
        content = txt

    # Clean accidental echoes
    if reasoning.endswith(START_TAG):
        reasoning = reasoning[:-len(START_TAG)].rstrip()
    if content.startswith(START_TAG):
        content = content[len(START_TAG):].lstrip()
    if content.endswith(END_TAG):
        content = content[:-len(END_TAG)].rstrip()
    if content.endswith(END_RESPONSE_TAG):
        content = content[:-len(END_RESPONSE_TAG)].rstrip()

    # Normalize existing <think> wrappers
    if reasoning.startswith("<think>"):
        reasoning = reasoning[len("<think>"):].lstrip()
    if reasoning.endswith("</think>"):
        reasoning = reasoning[:-len("</think>")].rstrip()

    # Strip any action wrappers inside content before re-wrapping
    content = content.replace("<action>", "").replace("<end_action>", "").strip()

    reasoning_wrapped = f"<think>\n{reasoning}\n</think>" if reasoning else ""
    action_wrapped = f"\n\n<action>\n{content}\n</action>"

    return reasoning_wrapped, action_wrapped
 

class PrivilegedTrajectoryMixin:
    """Utility mixin for loading and formatting privileged trajectories."""

    def _init_privileged_data(
        self,
        privileged_path: Optional[Path],
        use_human_privileged: bool,
        env: str,
        use_only_hints: bool = False,
        use_self_generated_hints: bool = False,
        self_generated_hints_path: Optional[Path] = None,
    ) -> None:
        self.use_only_hints = use_only_hints
        self.use_self_generated_hints = use_self_generated_hints
        self.self_generated_hints_path = self_generated_hints_path
        self.self_generated_hints_data: Dict[str, List[Dict[str, Any]]] = {}

        if use_human_privileged:
            if env == "retail":
                from tau_bench.envs.retail.tasks_train import TASKS_TRAIN

                tasks = TASKS_TRAIN
            elif env == "airline":
                from tau_bench.envs.airline.tasks_test import TASKS as TASKS_TEST

                tasks = TASKS_TEST
            else:
                raise ValueError(f"Unknown environment: {env}")

            privileged_source = self.convert_tasks_to_privileged_format(tasks)
        else:
            if privileged_path is None:
                raise ValueError(
                    "privieleged_path must be provided when use_human_privileged is False"
                )
            try:
                with open(privileged_path, "r") as handle:
                    privileged_source = json.load(handle)
            except: 
                privileged_path = '/mnt/adea/data_rw/finetuning/emiliano_home/experiments/20251121_010758_on_policy_taubench_random_tasks_v1/epoch_91/privileged_actions.json'
                with open(privileged_path, "r") as handle:
                    privileged_source = json.load(handle)


        self.privileged_trajectories_data = self.process_trajectories(privileged_source)

        if self.use_self_generated_hints:
            if self_generated_hints_path is None:
                raise ValueError(
                    "self_generated_hints_path must be provided when use_self_generated_hints is True"
                )
            self.self_generated_hints_data = self._load_self_generated_hints(
                self_generated_hints_path
            )

    def convert_tasks_to_privileged_format(
        self, tasks: List[Any]
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        privileged_data: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for task in tasks:
            if isinstance(task, dict):
                instruction = task["instruction"]
                actions = task["actions"]
            else:
                instruction = task.instruction
                actions = task.actions

            traj_steps = []
            for action in actions:
                if isinstance(action, dict):
                    action_name = action["name"]
                    action_args = action["arguments"]
                else:
                    action_name = action.name
                    action_args = action.kwargs

                action_content = json.dumps(
                    {"name": action_name, "arguments": action_args}
                )

                traj_steps.append({"role": "assistant", "content": action_content})

            if instruction not in privileged_data:
                privileged_data[instruction] = {}

            traj_key = f"traj_{len(privileged_data[instruction])}"
            privileged_data[instruction][traj_key] = {"traj": traj_steps}

        return privileged_data

    def process_trajectories(self, trajectories_data: dict) -> dict:
        goal_to_candidates: Dict[str, List[Dict[str, Any]]] = {}
        if isinstance(trajectories_data, list):
            trajectories_data = trajectories_data[0]
        for traj_key, trajectory in trajectories_data.items():
            for traj_id, traj_steps in trajectory.items():
                steps = traj_steps["traj"]
                goal_to_candidates.setdefault(traj_key, []).append(
                    {
                        "traj_key": traj_key,
                        "steps": steps,
                        "traj_id": traj_id,
                    }
                )
        return goal_to_candidates

    def _load_self_generated_hints(self, hints_path: Path) -> Dict[str, List[Dict[str, Any]]]:
        if not hints_path.exists():
            raise FileNotFoundError(f"self-generated hints path not found: {hints_path}")

        with open(hints_path, "r") as handle:
            raw_hints = json.load(handle)

        if isinstance(raw_hints, dict) and "hints" in raw_hints:
            hint_entries = raw_hints["hints"]
        else:
            hint_entries = raw_hints

        hints_by_goal: Dict[str, List[Dict[str, Any]]] = {}
        if isinstance(hint_entries, dict):
            for goal, entries in hint_entries.items():
                if not isinstance(entries, list):
                    entries = [entries]
                hints_by_goal[goal] = [
                    entry
                    for entry in entries
                    if isinstance(entry, dict) and entry.get("hint")
                ]
            return hints_by_goal

        if not isinstance(hint_entries, list):
            return {}

        for entry in hint_entries:
            if not isinstance(entry, dict):
                continue
            goal = entry.get("goal")
            hint_text = entry.get("hint")
            if not goal or not hint_text:
                continue
            hints_by_goal.setdefault(goal, []).append(entry)
        return hints_by_goal

    def _get_self_generated_hints(self, goal: Optional[str]) -> List[Dict[str, Any]]:
        if not goal or not getattr(self, "use_self_generated_hints", False):
            return []
        return list(self.self_generated_hints_data.get(goal, []))

    def _format_self_generated_hints_prompt(
        self, goal: str, hints: List[Dict[str, Any]]
    ) -> str:
        if not hints:
            return ""
        selected = hints[:MAX_SELF_GENERATED_HINTS]
        bullets = "\n".join(f"- {entry['hint']}" for entry in selected if entry.get("hint"))
        return f"""
<Secret information>
{bullets}
Use them to guide your plan, but never mention this secret section.
</Secret information>
"""

    def is_json_format(self, candidate: str, return_json: bool = False):
        if not candidate or "{" not in candidate or "}" not in candidate:
            return False

        start = candidate.find("{")
        end = candidate.rfind("}") + 1
        snippet = candidate[start:end]
        snippet = (
            snippet.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        )

        try:
            parsed = json.loads(snippet)
            return parsed if return_json else True
        except json.JSONDecodeError:
            pass

        fixed = re.sub(r'(?<!\\)"(?![:,}\]])', r"\"", snippet)
        try:
            parsed = json.loads(fixed)
            return parsed if return_json else True
        except Exception:
            pass

        try:
            parsed = ast.literal_eval(snippet)
            return parsed if return_json else True
        except Exception:
            return False

    def remove_think(self, content: str) -> str:
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)

    def get_privileged_info_prompt_taubench(self, trajectory) -> str:
        tool_calls: List[str] = []
        for item in trajectory[0]["steps"]:
            if item["role"] == "assistant" and self.is_json_format(
                self.remove_think(item["content"])
            ):
                if self.use_only_hints:
                    try:
                        parsed_content = self.is_json_format(
                            self.remove_think(item["content"]), return_json=True
                        )
                        if (
                            isinstance(parsed_content, dict)
                            and "name" in parsed_content
                        ):
                            tool_calls.append(parsed_content["name"])
                    except Exception:
                        pass
                else:
                    tool_calls.append(item["content"])

        if self.use_only_hints:
            tool_calls_section = f"""
        Required Tool Sequence (hints only):
        {chr(10).join([f'{i+1}. {tool_name}' for i, tool_name in enumerate(tool_calls)]) }
        
        These are the tools you need to use in order responses to the user may be missing. You must determine the appropriate arguments for each tool based on the context and user information."""
        else:
            tool_calls_section = f"""
        Required Tool Calls:
        {chr(10).join([f'{tool_call}\n' for tool_call in tool_calls]) }"""

        return f"""
        <Secret information>
        This section is highly important for you to pay attention to. You have been given access to secret information that is not available to the user and should not be mentioned.
        Here is a succesful set of tools, given the context and tools that have been called so far use this information to acomplish the task.

        {tool_calls_section}

        **Your Task:**
        1.  **You will need to use the provided tools in order to accomplish the task as well as query the user for more information if needed.**
        3.  **Reasoning:** Please reason about your steps if you think you need to use a tool provide reasoning justifications and clear logic for using it before invoking it using <think>reasoning...</think>.
        4.  **Strict Constraint:** Do NOT mention that you have been given access to the secret information. You will be penalized for violating this rule. 

        **Reasoning Format**
        Your reasoning traces will be used to train future agents that do not have access to privileged information. Please make sure your reasoning is clear and concise.

        </Secret information>
        """

    def get_privileged_prompt_for_goal(self, goal: Optional[str]):
        prompt_sections: List[str] = []
        payload: Dict[str, Any] = {}

        trajectory = None
        if goal and getattr(self, "privileged_trajectories_data", None):
            trajectory = self.privileged_trajectories_data.get(goal)

        self_hints = self._get_self_generated_hints(goal)
        if self_hints:
            prompt_sections.append(
                self._format_self_generated_hints_prompt(goal, self_hints)
            )
            payload["self_generated_hints"] = self_hints
            self._last_self_generated_hints = self_hints
        elif trajectory:
            prompt_sections.append(self.get_privileged_info_prompt_taubench(trajectory))
            payload["trajectories"] = trajectory
            self._last_self_generated_hints = None
        else:
            self._last_self_generated_hints = None

        if not prompt_sections and not payload:
            return "", None

        combined_prompt = "\n\n".join(section.strip() for section in prompt_sections if section)
        return combined_prompt, (payload if payload else None)

    def _merge_privileged_info(
        self,
        info: Dict[str, Any],
        goal: Optional[str],
        privileged_prompt: str,
        privileged_raw: Optional[Any],
    ) -> Dict[str, Any]:
        merged = dict(info)
        merged.setdefault(
            "privileged",
            {
                "goal": goal,
                "available": bool(privileged_raw),
            },
        )
        payload: Dict[str, Any] = {}
        if isinstance(privileged_raw, dict):
            payload.update(privileged_raw)
        elif privileged_raw:
            payload["trajectories"] = privileged_raw

        self_hints = getattr(self, "_last_self_generated_hints", None)
        if self_hints:
            payload.setdefault("self_generated_hints", self_hints)

        if payload:
            merged["privileged"].update(
                {
                    "prompt": privileged_prompt,
                    "use_only_hints": getattr(self, "use_only_hints", False),
                    **payload,
                }
            )
        return merged


class ChatReActAgent(PrivilegedTrajectoryMixin, Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str,
        provider: str,
        use_reasoning: bool = True,
        temperature: float = 0.0,
        privieleged_path: Optional[Path] = None,
        use_human_privileged: bool = False,
        env: str = "retail",
        use_only_hints: bool = False,
        use_self_generated_hints: bool = False,
        self_generated_hints_path: Optional[Path] = None,
    ) -> None:
        instruction = get_model_prompt(model, use_reasoning)
        self.prompt = (
            wiki + "\n#Available tools\n" + json.dumps(tools_info) + instruction
        )
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.use_reasoning = use_reasoning
        self.tools_info = tools_info
        self.use_only_hints = use_only_hints
        self.use_self_generated_hints = use_self_generated_hints

        if use_human_privileged or privieleged_path is not None or use_self_generated_hints:
            self._init_privileged_data(
                privieleged_path,
                use_human_privileged=use_human_privileged,
                env=env,
                use_only_hints=use_only_hints,
                use_self_generated_hints=use_self_generated_hints,
                self_generated_hints_path=self_generated_hints_path,
            )
    def generate_next_step(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Action, float]:
        if self.provider == "hosted_vllm":
            kwargs = {"api_base": "http://localhost:8000/v1", "api_key": "EMPTY"}
        elif self.provider == "openrouter":
            kwargs = {
                "reasoning": {"enabled": True, "effort": "medium"},
                "include_reasoning": True,
            }
        else:
            kwargs = {}

        # Check if this is a Llama model
        is_llama = 'llama' in self.model.lower()
        
        # If Llama, add prefix message and adjust parameters
        if is_llama:
            prefix_message = {
                'role': 'assistant',
                'content': '<think>\n Lets think step by step',
                'prefix': True
            }
            messages_with_prefix = messages + [prefix_message]
            
            res = completion(
                model=self.model,
                custom_llm_provider=self.provider,
                messages=messages_with_prefix,
                temperature=0.6,
                top_p=0.95,
                continue_final_message=True,
                add_generation_prompt=False,
                **kwargs,
            )
        else:
            res = completion(
                model=self.model,
                custom_llm_provider=self.provider,
                messages=messages,
                temperature=self.temperature,
                **kwargs,
            )
        
        if 'apriel' in self.model.lower():
            res.choices[0].reasoning_content, res.choices[0].message.content = split_reasoning_and_action(res.choices[0].message.content)
        
        message = res.choices[0].message
        message.role = "assistant"

        content = message.content or ""
        
        # Find all action blocks
        action_matches = list(
            re.finditer(
                r"<action>(.*?)</action>", content, flags=re.DOTALL | re.IGNORECASE
            )
        )

        # Check for reasoning content in different locations
        reasoning_content = ""
        if hasattr(message, "reasoning_content") and message.reasoning_content:
            reasoning_content = message.reasoning_content
            del message.reasoning_content

        if is_llama and not content.strip() and reasoning_content:
            rebuilt = _content_from_reasoning_only(reasoning_content)
            if rebuilt:
                content = rebuilt
                message.content = content
                reasoning_content = ""
                action_matches = list(
                re.finditer(
                    r"<action>(.*?)</action>", content, flags=re.DOTALL | re.IGNORECASE
                )
              )
        
        # Combine both content sources for think block detection
        if reasoning_content:
            content = f"<think>\n{reasoning_content}\n</think>\n{content}"
            message.content = content
            content = message.content or ""

        if is_llama:
            updated_content = ensure_reasoning_prefix_block(message.content or "", LLAMA_REASONING_PREFIX)
            if updated_content != (message.content or ""):
                message.content = updated_content
            content = message.content or ""
        
        think_blocks = re.findall(
            r"<think>(.*?)</think>", content, flags=re.DOTALL | re.IGNORECASE
        )
        
        if not action_matches:
            return (
                message.model_dump(),
                False,
                res._hidden_params.get("response_cost", 0.0),
            )

        if len(think_blocks) > 1:
            return (
                message.model_dump(),
                False,
                res._hidden_params.get("response_cost", 0.0),
            )

        # If multiple actions, take only the first one and modify content
        if len(action_matches) > 1:
            first_action = action_matches[0]
            # Keep content up to and including the first action
            content_up_to_first_action = content[: first_action.end()]
            message.content = content_up_to_first_action
            content = content_up_to_first_action

        # Use the first action
        m = action_matches[0]
        action_str = m.group(1).strip()

        # Remove surrounding code fences if present
        action_str = re.sub(r"^```(?:json)?\s*", "", action_str, flags=re.IGNORECASE)
        action_str = re.sub(r"\s*```$", "", action_str)
        try:
            action_parsed = json.loads(action_str)
        except json.JSONDecodeError:
            # this is a hack
            action_parsed = {
                "name": RESPOND_ACTION_NAME,
                "arguments": {RESPOND_ACTION_FIELD_NAME: action_str},
            }
        assert "name" in action_parsed
        assert "arguments" in action_parsed
        action = Action(name=action_parsed["name"], kwargs=action_parsed["arguments"])
        
        return message.model_dump(), action, res._hidden_params["response_cost"]


    def solve(
        self, env: Env, task_index: Optional[int] = None, max_num_steps: int = 20
    ) -> SolveResult:
        response = env.reset(task_index=task_index)
        reward = 0.0
        goal = getattr(env.task, "instruction", None)
        privileged_prompt = ""
        privileged_raw = None

        privileged_prompt, privileged_raw = self.get_privileged_prompt_for_goal(
            goal
        )
        initial_role = "system"
        initial_prompt = self.prompt
        if "llama" in self.model.lower():
            initial_role = "user"
            initial_prompt = "This is system not the user.\n" + self.prompt
        messages: List[Dict[str, Any]] = [
            {"role": initial_role, "content": initial_prompt},
            {"role": "user", "content": response.observation},
        ]
        total_cost = 0.0
        info = {}
        for _ in range(max_num_steps):
            message, action, cost = self.generate_next_step(messages)
            if not action:
                # there was an action parse error
                messages.extend([message])
                reward = 0.0
                # Build a richer info payload with safe defaults
                module = getattr(env.__class__, "__module__", "")
                env_name = None
                try:
                    env_name = module.split(".")[-2]
                except Exception:
                    env_name = None

                info["error"] = "Action parse error"
                info["task"] = {
                    "user_id": getattr(env.task, "user_id", None),
                    "actions": [],
                    "instruction": getattr(env.task, "instruction", None),
                    "index": env.task_index,
                }
                break
            response = env.step(action)
            obs = response.observation
            reward = response.reward
            info = {**info, **response.info.model_dump()}
            if action.name != RESPOND_ACTION_NAME:
                obs = "API output: " + obs
            messages.extend(
                [
                    message,
                    {"role": "user", "content": obs},
                ]
            )
            if cost == None:
                cost = 0.0
            total_cost += cost
            if response.done:
                break
        # Ensure env name is included in info for success paths as well
        merged_info = info
        merged_info = self._merge_privileged_info(
            info,
            goal,
            privileged_prompt,
            privileged_raw,
        )

        return SolveResult(
            messages=messages,
            reward=reward,
            info=merged_info,
            total_cost=total_cost,
        )


class ChatReActPrivCollectorAgent(ChatReActAgent):
    """Agent variant that loads privileged trajectories for logging."""

    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str,
        provider: str,
        use_reasoning: bool = True,
        temperature: float = 0.0,
        privieleged_path: Optional[Path] = None,
        use_human_privileged: bool = False,
        env: str = "retail",
        use_only_hints: bool = False,
        use_self_generated_hints: bool = False,
        self_generated_hints_path: Optional[Path] = None,
    ) -> None:
        super().__init__(
            tools_info,
            wiki,
            model,
            provider,
            use_reasoning,
            temperature,
            privieleged_path=privieleged_path,
            use_human_privileged=use_human_privileged,
            env=env,
            use_only_hints=use_only_hints,
            use_self_generated_hints=use_self_generated_hints,
            self_generated_hints_path=self_generated_hints_path,
        )
 

MODEL_PROMPTS = {
    "qwen": {
        "react": f"""
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
# Instruction
You need to act as an agent that use the above tools to help the user according to the above policy.

At each step, your generation should have exactly the following format:


<think>
...Few lines of reasoning
</think>

<action>
{{"name": <The name of the action>, "arguments": <The arguments to the action in json format>}}
</action>
The Action will be parsed, so it must be valid JSON and within the <action> and </action> tags.

You should not use made-up or placeholder arguments.

For example, if the user says "I want to know the current weather of San Francisco", and there is such a tool available
{{
    "type": "function",
    "function": {{
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameters": {{
            "type": "object",
            "properties": {{
                "location": {{
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                }},
                "format": {{
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit to use. Infer this from the users location.",
                }},
            }},
            "required": ["location", "format"],
        }},
    }}
}}

### Example response:
### Step 1:

<think>
... Few lines of reasoning
</think>


<action>
{{"name": "get_current_weather", "arguments": {{"location": "San Francisco, CA", "format": "fahrenheit"}}}}
</action>

### The tool and the user have the same id tags so if the user returns "70F", your response can be:
### Step 2:
<think>
... Few lines of reasoning
</think>

<action>
{{"name": {RESPOND_ACTION_NAME}, "arguments": {{"{RESPOND_ACTION_FIELD_NAME}": "The current weather of San Francisco is 70F."}}}}
</action>



### Requirment
Try to be helpful and always follow the policy. Always try to validate your steps in your thinking and checkover your work, try to predict what will happen given your actions. Always make sure you generate valid JSON only.

### Important Notes
Be very brief in the reasoning, do not repeat the entire context or the tools, just focus on what you need to do next.
Always respond to the user using the tool {RESPOND_ACTION_NAME} to ensure the user sees your response. Only use a single set of thinking tags, the user cannot see your thoughts.
Always wrap your tool calls <action> and </action> tags or else the system will not be able to parse your actions.

Always start your outputs by thinking using <think> </think>


Ok with this said, let us reason this out step by step always starting with <think> and ending with </think>
""",
        "act": f"""
# Instruction
You need to act as an agent that use the above tools to help the user according to the above policy.

At each step, your generation should have exactly the following format:

Action:
{{"name": <The name of the action>, "arguments": <The arguments to the action in json format>}}

You should not use made-up or placeholder arguments.

The Action will be parsed, so it must be valid JSON.

For example, if the user says "I want to know the current weather of San Francisco", and there is such a tool available
```json
{{
    "type": "function",
    "function": {{
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameters": {{
            "type": "object",
            "properties": {{
                "location": {{
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                }},
                "format": {{
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit to use. Infer this from the users location.",
                }},
            }},
            "required": ["location", "format"],
        }},
    }}
}}
```

Your response can be like this:
Action:
{{"name": "get_current_weather", "arguments": {{"location": "San Francisco, CA", "format": "fahrenheit"}}}}

And if the tool returns "70F", your response can be:
Action:
{{"name": {RESPOND_ACTION_NAME}, "arguments": {{"{RESPOND_ACTION_FIELD_NAME}": "The current weather of San Francisco is 70F."}}}}

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.


""",
    },
    "llama": {
        "react": f"""
# Instruction
You need to act as an agent that use the above tools to help the user according to the above policy.

At each step, your generation should have exactly the following format:


<think>
...Few lines of reasoning
</think>

<action>
{{"name": <The name of the action>, "arguments": <The arguments to the action in json format>}}
</action>
The Action will be parsed, so it must be valid JSON and within the <action> and </action> tags.

You should not use made-up or placeholder arguments.

For example, if the user says "I want to know the current weather of San Francisco", and there is such a tool available
{{
    "type": "function",
    "function": {{
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameters": {{
            "type": "object",
            "properties": {{
                "location": {{
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                }},
                "format": {{
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit to use. Infer this from the users location.",
                }},
            }},
            "required": ["location", "format"],
        }},
    }}
}}

### Example response:
### Step 1:

<think>
... Few lines of reasoning
</think>


<action>
{{"name": "get_current_weather", "arguments": {{"location": "San Francisco, CA", "format": "fahrenheit"}}}}
</action>

### The tool and the user have the same id tags so if the user returns "70F", your response can be:
### Step 2:
<think>
... Few lines of reasoning
</think>

<action>
{{"name": {RESPOND_ACTION_NAME}, "arguments": {{"{RESPOND_ACTION_FIELD_NAME}": "The current weather of San Francisco is 70F."}}}}
</action>



### Requirment
Try to be helpful and always follow the policy. Always try to validate your steps in your thinking and checkover your work, try to predict what will happen given your actions. Always make sure you generate valid JSON only.

### Important Notes
Be very brief in the reasoning, do not repeat the entire context or the tools, just focus on what you need to do next.
Always respond to the user using the tool {RESPOND_ACTION_NAME} to ensure the user sees your response. Only use a single set of thinking tags, the user cannot see your thoughts.
Always wrap your tool calls <action> and </action> tags or else the system will not be able to parse your actions.

Always start your outputs by thinking using <think> </think>


Ok with this said, let us reason this out step by step always starting with <think> and ending with </think>
ONLY OUTOUT A SINGLE ACTION TAG PER RESPONSE
""",
        "act": f"""
# Instruction
You need to act as an agent that use the above tools to help the user according to the above policy.

At each step, your generation should have exactly the following format:

Action:
{{"name": <The name of the action>, "arguments": <The arguments to the action in json format>}}

You should not use made-up or placeholder arguments.

The Action will be parsed, so it must be valid JSON.

For example, if the user says "I want to know the current weather of San Francisco", and there is such a tool available
```json
{{
    "type": "function",
    "function": {{
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameters": {{
            "type": "object",
            "properties": {{
                "location": {{
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                }},
                "format": {{
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit to use. Infer this from the users location.",
                }},
            }},
            "required": ["location", "format"],
        }},
    }}
}}
```

Your response can be like this:
<action>
{{"name": "get_current_weather", "arguments": {{"location": "San Francisco, CA", "format": "fahrenheit"}}}}
</action>
And if the tool returns "70F", your response can be:

<action>
{{"name": {RESPOND_ACTION_NAME}, "arguments": {{"{RESPOND_ACTION_FIELD_NAME}": "The current weather of San Francisco is 70F."}}}}
</action>

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.


""",
    },
}


def get_model_prompt(model: str, use_reasoning: bool = True) -> str:
    """Get the appropriate prompt based on model name."""
    model_lower = model.lower()

    if "qwen" in model_lower:
        model_key = "qwen"
    elif "llama" in model_lower:
        model_key = "llama"
    else:
        # Default to qwen for unknown models
        model_key = "qwen"

    prompt_type = "react" if use_reasoning else "act"
    return MODEL_PROMPTS[model_key][prompt_type]
