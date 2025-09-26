import gradio as gr
import joblib
import numpy as np

# ----------------------
# Load Trained Model
# ----------------------
model = joblib.load("salary_LR.pkl")

# Prediction Function
def predict_salary(experience):
    try:
        exp = float(experience)
        pred = model.predict(np.array([[exp]]))
        return f"💰 Predicted Salary: {pred[0]:,.2f}"
    except Exception:
        return "⚠️ Please enter a valid number."


# ----------------------
# Custom CSS Theme
# ----------------------
custom_css = """
body {
  font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
  margin: 0; padding: 0;
  background: linear-gradient(135deg, #141E30, #243B55);
  color: #fff;
}
header {
  position: sticky; top: 0;
  background: rgba(0,0,0,0.85);
  padding: 15px 40px;
  display: flex; justify-content: space-between; align-items: center;
  z-index: 1000;
}
header h1 { color: #00c9a7; font-size: 24px; margin: 0; }
nav a {
  margin-left: 20px; text-decoration: none; color: #fff;
  transition: color 0.3s;
}
nav a:hover { color: #00c9a7; }

.hero {
  height: 100vh;
  display: flex; justify-content: center; align-items: center; text-align: center;
  background: url('https://images.unsplash.com/photo-1531297484001-80022131f5a1') no-repeat center/cover;
  position: relative;
}
.hero::after {
  content: ''; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
  background: rgba(0,0,0,0.6);
}
.hero-content {
  position: relative; z-index: 1; max-width: 700px; color: #fff;
}
.hero h2 { font-size: 52px; margin-bottom: 20px; }
.hero p { font-size: 20px; margin-bottom: 30px; }
.hero button {
  padding: 15px 30px; background: #00c9a7;
  border: none; border-radius: 8px; font-size: 18px; font-weight: bold;
  cursor: pointer; transition: transform 0.3s, background 0.3s;
}
.hero button:hover { transform: scale(1.05); background: #00a88c; }

.features {
  display: flex; flex-wrap: wrap; justify-content: center;
  padding: 60px 20px; background: #1c1c1c;
}
.feature {
  flex: 1 1 250px; margin: 20px; padding: 30px;
  border-radius: 15px; background: #2c2c2c; text-align: center;
  transition: transform 0.3s;
}
.feature:hover { transform: translateY(-10px); }
.feature h3 { margin-bottom: 15px; color: #00c9a7; }

.form-section {
  padding: 60px 20px; text-align: center; background: #0f2027;
}
.form-card {
  background: #fff; color: #333; max-width: 400px;
  margin: auto; padding: 30px; border-radius: 15px;
  box-shadow: 0 8px 20px rgba(0,0,0,0.3);
}
.form-card h3 { margin-bottom: 20px; color: #007BFF; }
.result {
  margin-top: 20px; font-size: 18px; color: #28a745; font-weight: bold;
}

.testimonials {
  padding: 60px 20px; background: #1c1c1c; text-align: center;
}
.testimonial-card {
  background: #2c2c2c; color: #fff; padding: 20px;
  margin: 15px auto; max-width: 500px; border-radius: 12px;
  box-shadow: 0 5px 15px rgba(0,0,0,0.3);
}
.testimonial-card h4 { margin-top: 10px; color: #00c9a7; }

footer {
  background: #111; padding: 20px; text-align: center;
  font-size: 14px; color: #aaa;
}
"""

# ----------------------
# Gradio App Layout
# ----------------------
with gr.Blocks(css=custom_css, title="Salary Prediction App") as demo:

    # Navbar
    gr.HTML("""
    <header>
      <h1>💼 Salary Prediction</h1>
      <nav>
        <a href="#features">Features</a>
        <a href="#predict">Try Now</a>
        <a href="#testimonials">Reviews</a>
      </nav>
    </header>
    """)

    # Hero Section
    gr.HTML("""
    <section class="hero">
      <div class="hero-content">
        <h2>Predict Your Salary Instantly</h2>
        <p>Enter your years of experience and get an accurate salary prediction using Machine Learning.</p>
        <a href="#predict"><button>🚀 Try Now</button></a>
      </div>
    </section>
    """)

    # Features Section
    gr.HTML("""
    <section class="features" id="features">
      <div class="feature">
        <h3>⚡ Fast</h3>
        <p>Instant predictions powered by trained machine learning models.</p>
      </div>
      <div class="feature">
        <h3>🔍 Accurate</h3>
        <p>Our model is built on real-world data for reliable results.</p>
      </div>
      <div class="feature">
        <h3>🌐 Easy to Use</h3>
        <p>Simply enter years of experience and get your salary estimate.</p>
      </div>
    </section>
    """)

    # Salary Prediction Form
    with gr.Column(elem_id="predict"):
        gr.HTML("""<section class="form-section"><div class="form-card"><h3>💡 Salary Predictor</h3>""")
        exp = gr.Number(label="Enter years of experience", value=3)
        predict_btn = gr.Button("Predict Salary")
        result = gr.Textbox(label="Result", interactive=False)
        gr.HTML("</div></section>")
        predict_btn.click(fn=predict_salary, inputs=exp, outputs=result)

    # Testimonials Section
    gr.HTML("""
    <section class="testimonials" id="testimonials">
      <h2>What People Say</h2>
      <div class="testimonial-card">
        <p>"This tool helped me negotiate my new job offer with confidence!"</p>
        <h4>🌸 Aylaa – HR Manager</h4>
      </div>
      <div class="testimonial-card">
        <p>"As a software engineer, this app gave me clarity on my market value."</p>
        <h4>💻 Mahrukh – Software Engineer</h4>
      </div>
    </section>
    """)

    # Footer
    gr.HTML("""<footer><p>© 2025 Salary Prediction App. All rights reserved.</p></footer>""")


# ----------------------
# Launch App
# ----------------------
if __name__ == "__main__":
    demo.launch()
