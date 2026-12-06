"""OpenAI-compatible chat and model-list API client."""
import json
import re
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from prompt_presets import read_prompt

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('API 地址发生重定向，请使用最终基础 URL')

def call(base, key, path, payload=None, *, local=False, timeout=60):
    base = str(base).strip().rstrip('/')
    parsed = urlsplit(base)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('API 地址无效，请填写基础 URL')
    if not key and not local: raise ValueError('请先填写 API Key')
    headers={'Accept':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    body=None
    if payload is not None:
        body=json.dumps(payload,ensure_ascii=False).encode('utf-8')
        headers['Content-Type']='application/json'
    req=urllib.request.Request(base+path,data=body,headers=headers)
    try:
        handlers = [NoRedirect, urllib.request.ProxyHandler({})] if local else [NoRedirect]
        with urllib.request.build_opener(*handlers).open(req,timeout=timeout) as response:
            return json.loads(response.read(8*1024*1024).decode('utf-8'))
    except urllib.error.HTTPError as exc:
        msg=exc.read(2048).decode('utf-8',errors='replace')
        if key: msg=msg.replace(key,'[已隐藏]')
        raise RuntimeError('API 请求失败（HTTP %s）：%s' % (exc.code,msg)) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        msg=str(exc).replace(key,'[已隐藏]') if key else str(exc)
        raise RuntimeError('无法连接 API，请检查地址和网络：'+msg) from None

def model_list(base, key):
    data=call(base,key,'/models')
    items=data.get('data')
    if not isinstance(items,list): raise ValueError('服务未返回兼容的模型列表，可手动输入模型名称')
    return sorted({str(x['id']) for x in items if isinstance(x,dict) and x.get('id')},key=str.casefold)

def extract_prompt(content):
    """Extract official Qwen structured output; keep ordinary text unchanged."""
    content = content.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', content, flags=re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else content
    if candidate.startswith('{') or fenced:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError('提示词优化返回的 JSON 格式不完整，请重试或调整模型') from exc
        if not isinstance(value, dict) or not isinstance(value.get('rewritten_prompt'), str) or not value['rewritten_prompt'].strip():
            raise ValueError('提示词优化结果缺少 rewritten_prompt，请检查所选预设和模型')
        return value['rewritten_prompt'].strip()
    return content

def optimize(text, config, *, local=False):
    text=str(text).strip()
    if not text: raise ValueError('请输入提示词')
    preset = read_prompt(config['preset'])
    if guidance := config.get('rewrite_guidance'):
        preset += '\n\n本次改写的发散程度（需遵守上文的输出格式和用户明确要求）：' + guidance
    payload={'model':config['model'], 'messages':[{'role':'system','content':preset},{'role':'user','content':text}], 'temperature':float(config.get('temperature',0.9)), 'top_p':float(config.get('top_p',0.7)), 'max_tokens':int(config.get('max_tokens',1024))}
    data=call(config['api_url'],config['_key'],'/chat/completions',payload,
              local=local, timeout=120 if local else 60)
    try: result=data['choices'][0]['message']['content']
    except (KeyError,IndexError,TypeError): raise ValueError('API 未返回有效的提示词') from None
    if not isinstance(result,str) or not result.strip(): raise ValueError('API 返回空内容')
    return {'success':True,'text':extract_prompt(result)}
