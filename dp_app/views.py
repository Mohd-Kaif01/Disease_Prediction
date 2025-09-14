from django.shortcuts import render
import pandas as pd
import os
import joblib 
from . models import History
path=os.path.dirname(__file__)
model=joblib.load(open(os.path.join(path,'best_model.pkl'),'rb'))
label_encoder=joblib.load(open(os.path.join(path,'label_encoder.pkl'),'rb'))

# Create your views here.
def index(req):
    return render(req,"index.html")
def prediction(req):
    if req.method=='POST':
        fever = req.POST['fever']
        headache = req.POST['headache']
        nausea = req.POST['nausea']
        vomiting = req.POST['vomiting']
        fatigue = req.POST['fatigue']
        joint_pain = req.POST['joint_pain']
        skin_rash = req.POST['skin_rash']
        cough = req.POST['cough']
        weight_loss = req.POST['weight_loss']
        yellow_eyes = req.POST['yellow_eyes']
        symptoms=["fever","headache","nausea","vomiting","fatigue","joint_pain","skin_rash","cough","weight_loss","yellow_eyes"]
        user_input=[fever,headache,nausea,vomiting,fatigue,joint_pain,skin_rash,cough,weight_loss,yellow_eyes]
        input_df=pd.DataFrame([user_input],columns=symptoms)
        result=model.predict(input_df)[0]
        res=label_encoder.inverse_transform([result])[0]
        his=History(fever=fever,headache=headache,nausea=nausea,vomiting=vomiting,fatigue=fatigue,joint_pain=joint_pain,skin_rash=skin_rash,cough=cough,weight_loss=weight_loss,yellow_eyes=yellow_eyes,res=res)
        his.save()
        return render(req,"prediction.html",{"res":res})
    return render(req,"prediction.html")
def fprediction(req):
    if req.method == 'POST' and req.FILES.get('csv_file'):
        csv_file = req.FILES['csv_file']

        try:
            # Read uploaded CSV
            df = pd.read_csv(csv_file)

            # Expected input features
            input_columns = [
                "fever", "headache", "nausea", "vomiting", "fatigue",
                "joint_pain", "skin_rash", "cough", "weight_loss", "yellow_eyes"
            ]

            # Check if all required columns exist
            if not all(col in df.columns for col in input_columns):
                return render(req, "fprediction.html", {
                    "error": "CSV must include the following columns: " + ", ".join(input_columns)
                })

            # Make predictions
            predictions_encoded = model.predict(df[input_columns])
            predictions = label_encoder.inverse_transform(predictions_encoded)

            # Add prediction to dataframe
            df["Predicted Disease"] = predictions

            return render(req, "fprediction.html", {"results": df})

        except Exception as e:
            return render(req, "fprediction.html", {"error": "Error processing file: " + str(e)})

    return render(req, "fprediction.html")


def history(req):
    his=History.objects.all()
    return render(req,"history.html",{"his":his})