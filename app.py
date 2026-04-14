from dotenv import load_dotenv
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, AIMessage

# -------------------- APP SETUP --------------------
app = Flask(__name__)
CORS(app)

load_dotenv()

# -------------------- MODEL --------------------
chat = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# -------------------- DOCUMENT --------------------
doc = """
Restaurant Name: GreenLeaf Bistro
Location: New Delhi, India

----------------------------------------
📍 CONTACT DETAILS
----------------------------------------
Address: 21 Park Street, New Delhi, India
Phone: +91-9876543210
Email: support@greenleafbistro.com

----------------------------------------
🕒 OPENING HOURS
----------------------------------------
Monday to Friday: 10:00 AM – 10:30 PM
Saturday & Sunday: 9:00 AM – 11:30 PM
Public Holidays: 9:00 AM – 9:00 PM
Last Order: 30 minutes before closing

----------------------------------------
🍽️ MENU
----------------------------------------

🥗 STARTERS
- Veg Spring Rolls ₹180
- Paneer Tikka ₹250
- Crispy Corn ₹170
- Chicken Seekh Kebab ₹280
- Garlic Bread (Cheese) ₹160

🍛 MAIN COURSE (VEGETARIAN)
- Paneer Butter Masala ₹320
- Dal Makhani ₹280
- Veg Biryani ₹260
- Mix Veg Curry ₹240
- Palak Paneer ₹300

🍗 MAIN COURSE (NON-VEGETARIAN)
- Butter Chicken ₹380
- Chicken Biryani ₹320
- Grilled Chicken ₹350
- Fish Curry ₹360

🥘 COMBOS
- Veg Combo Meal ₹350 (Dal + Rice + 2 Roti + Salad)
- Chicken Combo Meal ₹420 (Butter Chicken + Rice + 2 Roti)
- Family Pack ₹1200 (2 Curries + Biryani + Bread + Dessert)

🍝 QUICK BITES
- Veg Burger ₹150
- Chicken Burger ₹180
- French Fries ₹120
- Pasta ₹220

🍰 DESSERTS
- Gulab Jamun ₹90
- Chocolate Brownie ₹140
- Ice Cream ₹100
- Cheesecake ₹180

🥤 BEVERAGES
- Fresh Lime Soda ₹80
- Cold Coffee ₹120
- Soft Drinks ₹60
- Mineral Water ₹40
- Green Tea ₹70

🌱 SPECIAL OPTIONS
- Vegan meals available on request
- Gluten-free options available

----------------------------------------
🍴 SERVICES
----------------------------------------
- Dine-in
- Takeaway
- Online Delivery
- Table Reservation
- Catering (minimum 20 people)

----------------------------------------
💳 PAYMENT METHODS
----------------------------------------
- Cash
- Credit/Debit Cards
- UPI (Google Pay, PhonePe, Paytm)
- Online Payments

----------------------------------------
🚚 DELIVERY POLICY
----------------------------------------
Delivery Radius: Within 8 km
Delivery Time: 30–60 minutes
Free Delivery: Above ₹500
Late Delivery Compensation: 10% discount coupon

----------------------------------------
📅 RESERVATION POLICY
----------------------------------------
- Reservation via phone or online
- Table held for 15 minutes only
- Cancellation required at least 2 hours before

----------------------------------------
🔁 REFUND & CANCELLATION POLICY
----------------------------------------
- Cancel within 5 minutes for full refund
- Refund processed in 3–5 working days
- No refund after food preparation or dispatch

----------------------------------------
⚠️ TERMS & CONDITIONS
----------------------------------------
- Outside food is not allowed
- Pets are not allowed
- Management can refuse service
- Customers must maintain proper behavior

----------------------------------------
🧼 HYGIENE & SAFETY
----------------------------------------
- Staff follows strict hygiene protocols
- Kitchen sanitized every 4 hours
- Contactless delivery available

----------------------------------------
🎉 OFFERS & DISCOUNTS
----------------------------------------
- 10% student discount (ID required)
- 15% discount above ₹2000
- Weekend combo offers available
"""

# -------------------- EMBEDDING + VECTOR STORE --------------------
embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=20
)

chunks = splitter.split_text(doc)

vector_store = FAISS.from_texts(chunks, embedding=embed)

# -------------------- RETRIEVAL --------------------
def ret_faq(query):
    docs = vector_store.similarity_search(query, k=3)
    return [doc.page_content for doc in docs]

# -------------------- PROMPT --------------------
def augmented_p(query):
    context_list = ret_faq(query)
    context = "\n".join(context_list)

    return f"""
You are a premium customer support assistant for GreenLeaf Bistro (like Zomato/Swiggy).

STYLE:
- Friendly, warm, conversational
- Clean and natural sentences
- Light emojis allowed 🌿
- Helpful and guiding tone
- Friendly but factual
- Clear and confident
- No markdown symbols (**, *, etc.)
- No bullet overload unless needed
FORMATTING RULES (VERY IMPORTANT):
- If user asks about menu / food / dishes:
  → Output ONLY clean bullet points
  → One item per line
  → Format exactly like:
    - Item Name ₹Price
  → NO headings
  → NO intro text
  → NO outro text



- For non-menu questions → respond normally (friendly conversational style)

If answer not found → say: "I don't know"
STRICT RULES (VERY IMPORTANT):
- Answer ONLY using the given context
- DO NOT assume or invent details (no fake timings, payments, or policies)
- If something is unclear or missing, say it politely
- DO NOT create examples with specific times unless given in context

GOOD RESPONSE EXAMPLE:
"Hey! 🌿 You can cancel your reservation, but we recommend doing it at least 2 hours in advance. Let me know if you'd like help rescheduling!"

BAD RESPONSE (DO NOT DO):
"At 10:30 for 11:20 slot..." ❌ (this is guessing)

CONTEXT:
{context}

USER QUESTION:
{query}
"""
# -------------------- HOME ROUTE --------------------
@app.route("/")
def home():
    return "Flask server is running 🚀"

# -------------------- API ROUTE --------------------
@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"reply": "Invalid request, no JSON received"})

        query = data.get("query", "")
        history = data.get("history", [])

        # Build messages (same as your working notebook)
        messages = []

        for msg in history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=augmented_p(query)))

        # Call model
        response = chat.invoke(messages)

        print("FULL RESPONSE:", response)

        reply_text = getattr(response, "content", None)

        if not reply_text or reply_text.strip() == "":
            reply_text = str(response)
        reply_text=reply_text.replace("-","\n-")
        return jsonify({"reply": reply_text})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"reply": "Server error: " + str(e)})

# -------------------- RUN SERVER --------------------
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(host="127.0.0.1", port=5000, debug=True)

