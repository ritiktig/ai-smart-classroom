from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

fan_model = pickle.load(open("fanspeed_model.pkl","rb"))
light_model = pickle.load(open("lightbrightness_model.pkl","rb"))

@app.route("/")
def home():
    return "AI Smart Classroom Server Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    temp = data["temp"]
    people = data["people"]
    ldr = data["ldr"]

    fan_speed = fan_model.predict([[temp, people]])[0]
    brightness = light_model.predict([[ldr]])[0]

    return jsonify({
        "fan": int(fan_speed),
        "light": int(brightness)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)