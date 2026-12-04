import tflite_runtime.interpreter as t, numpy as np, base64, json
i=t.Interpreter(model_path="/app/default_model.tslite"); i.allocate_tensors()
layers=[(11,4),(12,3),(13,2),(14,1),(15,6),(16,5)]
out={"layers":[]}
for w,b in layers:
    W=i.get_tensor(w).astype(np.float32); B=i.get_tensor(b).astype(np.float32)
    out["layers"].append({"shape":list(W.shape),"w":base64.b64encode(W.tobytes()).decode(),"b":base64.b64encode(B.tobytes()).decode()})
# reference vectors
rng=np.random.default_rng(0); refs=[]
for k in range(5):
    x=np.zeros((1,2,8,8),np.float32)
    if k==0: x[0,0,3,3]=x[0,0,4,4]=1; x[0,1,3,4]=x[0,1,4,3]=1
    else:
        m=rng.integers(0,3,(8,8)); x[0,0]=(m==1); x[0,1]=(m==2)
    i.set_tensor(i.get_input_details()[0]["index"],x); i.invoke()
    y=i.get_tensor(i.get_output_details()[0]["index"])[0]
    refs.append({"x":x[0].tolist(),"y":y.tolist()})
out["refs"]=refs
print(json.dumps(out))
