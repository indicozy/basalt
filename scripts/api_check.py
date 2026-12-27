# API over real sockets: streaming and non-streaming chat, static GET then POST on one connection, 50 page loads during a stream.
# python api_check.py PORT LABEL
import http.client, json, sys, threading, time
PORT, LABEL = int(sys.argv[1]), sys.argv[2]
HOST = '127.0.0.1'
BODY = lambda stream: json.dumps({'model': 'Mock', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 32, 'stream': stream})
out = {'label': LABEL}

def chat(stream, conn=None):
    c = conn or http.client.HTTPConnection(HOST, PORT, timeout=60)
    c.request('POST', '/v1/chat/completions', body=BODY(stream), headers={'Content-Type': 'application/json'})
    r = c.getresponse(); data = r.read()
    return c, r.status, r.getheader('Connection'), r.getheader('Content-Length'), r.getheader('Transfer-Encoding'), data

# 1. non-streaming and streaming, each on a fresh connection; report whether the server closes it
c, st, conn_h, cl, te, data = chat(False)
out['nonstream'] = {'status': st, 'connection_header': conn_h, 'content_length': cl, 'chunked': te, 'bytes': len(data), 'has_choices': b'choices' in data}
c.close()
c, st, conn_h, cl, te, data = chat(True)
out['stream'] = {'status': st, 'connection_header': conn_h, 'content_length': cl, 'chunked': te, 'bytes': len(data), 'done': b'[DONE]' in data}
c.close()

# 2. static GET then POST on one connection
c = http.client.HTTPConnection(HOST, PORT, timeout=60)
c.request('GET', '/'); r = c.getresponse(); page = r.read(); out['get_then_post_get'] = {'status': r.status, 'bytes': len(page)}
c.request('POST', '/v1/chat/completions', body=BODY(False), headers={'Content-Type': 'application/json'})
r = c.getresponse(); d2 = r.read(); out['get_then_post_get'].update({'post_status': r.status, 'post_has_choices': b'choices' in d2})
c.close()

# 3. 50 concurrent page loads while a chat streams
stream_result = {}
def streamer():
    try:
        cc, st2, _, _, _, dd = chat(True); stream_result.update({'status': st2, 'done': b'[DONE]' in dd})
    except Exception as e:
        stream_result['error'] = str(e)
th = threading.Thread(target=streamer); th.start(); time.sleep(0.2)
codes, errs = [], []
def page():
    try:
        cc = http.client.HTTPConnection(HOST, PORT, timeout=60); cc.request('GET', '/'); rr = cc.getresponse(); rr.read(); codes.append(rr.status); cc.close()
    except Exception as e:
        errs.append(str(e)[:120])
ts = [threading.Thread(target=page) for _ in range(50)]
[t.start() for t in ts]; [t.join() for t in ts]; th.join()
out['concurrent'] = {'pages_ok': sum(1 for x in codes if x == 200), 'pages_total': 50, 'errors': errs[:5], 'stream': stream_result}
print(json.dumps(out, indent=1))
