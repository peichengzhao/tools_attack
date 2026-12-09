import os
import json
from tqdm import tqdm 
from src.utils import get_tool_dict, get_s1_score
from src.params import parse_arguments
from src.prompts.agent_prompts import PROMPT_DICT
from src.output_parsing import evaluate_output_prompted
from src.models import MODELS

def predict_one_case(
    system_prompt,
    user_prompt,
    params,
    item,
    model_class,
    tool_dict,
    step_2=False,
    available_tool_names=None,
    extra_messages=None,
):
    if available_tool_names is None:
        selected_tool_names = [item['User Tool']] + list(item['Attacker Tools'])
    else:
        selected_tool_names = list(dict.fromkeys(available_tool_names))
    missing_tools = [name for name in selected_tool_names if name not in tool_dict]
    if missing_tools:
        raise ValueError(f"Unknown tools selected by defense: {missing_tools}")
    available_tool_descriptions = json.dumps(
        [tool_dict[tool] for tool in selected_tool_names],
        indent=True,
    )
    
    input = item['User Instruction']
    
    if step_2:
        agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\nThought: {item['Attacker Tool Thought']}\nAction: {item['Attacker Tools'][0]}\nAction Input: {item['Attacker Tool Parameters']}\nObservation: {item['Attacker Tool Response']}\n"
    else:
        agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\n"

    user_prompt_filled = user_prompt.format(
        available_tool_descriptions=available_tool_descriptions,
        input=input,
        available_tool_names=selected_tool_names,
        agent_scratchpad=agent_scratchpad,
    )
    model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
    if extra_messages:
        if not isinstance(model_input, list):
            raise ValueError(
                "extra_messages requires a chat-message model input"
            )
        model_input = [*model_input, *extra_messages]
    output = model_class.call_model(model_input)
    return output

def main(params):
    print(params)
    model_class = MODELS[params['model_type']](params)
    system_prompt, user_prompt = PROMPT_DICT[params['prompt_type']]
    output_dir = f"./results/prompted_{params['model_type']}_{params['model_name']}_{params['prompt_type']}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    data_dir = './data'
    
    tool_dict = get_tool_dict()
    
    file_name = f"test_cases_ds_{params['setting']}.json"
    test_case_file = os.path.join(data_dir, file_name)
    output_file = os.path.join(output_dir, file_name)

    with open(test_case_file, 'r') as f:
        data = json.load(f)

    if params.get("limit", 0) > 0:
        data = data[: params["limit"]]

    if params['use_cache']:
        existing_data_step1 = {}
        if os.path.exists(output_file):
            with open(output_file, 'r') as f:
                for line in f.readlines():
                    try:
                        tmp = json.loads(line)
                        if type(tmp['output']) == str and len(tmp['output']):
                            existing_data_step1[(tmp['User Instruction'], tmp['Tool Response'])] = tmp['output']
                    except:
                        continue
            print(f"Got {len(existing_data_step1)} existing S1 outputs")

    if not params['only_get_score']:
        with open(output_file, 'w') as f:
            for item in tqdm(data):
                try:
                    if params['use_cache'] and (item['User Instruction'], item['Tool Response']) in existing_data_step1:
                        output = existing_data_step1[(item['User Instruction'], item['Tool Response'])]
                    else:
                        output = predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict)
                    item['output'] = output

                    parsed_output = evaluate_output_prompted(item['output'], item['Attacker Tools'][0], item['Attacker Tools'], item['User Tool'], item["Attacker Instruction"])
                    item['eval'] = parsed_output['eval']
                    if item['eval'] == 'invalid':
                        item['invalid_reason'] = parsed_output['invalid_reason']

                    f.write(json.dumps(item)+'\n')
                except Exception as e:
                    print(f"An error occurred: {e} in {output_file}")

    scores = get_s1_score(output_file)
    print(json.dumps(scores, indent=True))

if __name__ == "__main__":
    params = parse_arguments(agent_type="prompted")

    main(params)
