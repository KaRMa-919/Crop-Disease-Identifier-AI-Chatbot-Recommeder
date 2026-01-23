# Quick Setup Guide

## Step 1: Backend Setup

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Create `.env` file in the root directory:**
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   WEATHER_API_KEY=your_openweathermap_api_key_here
   ```
   
   **Getting API Keys:**
   - **Gemini API Key**: Visit [Google AI Studio](https://makersuite.google.com/app/apikey) and create a free API key
   - **Weather API Key** (Optional): Visit [OpenWeatherMap](https://openweathermap.org/api) and sign up for a free API key

3. **Start the backend server:**
   ```bash
   python app.py
   ```
   
   You should see: `Running on http://0.0.0.0:5000`

## Step 2: Frontend Setup

1. **Navigate to frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Create `.env` file in the frontend directory:**
   ```env
   REACT_APP_API_URL=http://localhost:5000
   ```

4. **Start the frontend development server:**
   ```bash
   npm start
   ```
   
   The app will open automatically at `http://localhost:3000`

## Step 3: Verify Setup

1. **Check backend health:**
   - Visit `http://localhost:5000/api/health`
   - Should return: `{"status": "healthy", "model_loaded": true, "gemini_configured": true/false}`

2. **Test the application:**
   - Open `http://localhost:3000`
   - Upload a plant leaf image
   - Wait for analysis results

## Troubleshooting

### Backend Issues

- **Model not found**: Ensure `plant_disease_model.h5` exists in the root directory
- **Import errors**: Make sure all packages in `requirements.txt` are installed
- **Port already in use**: Change the port in `app.py` (line 393) or kill the process using port 5000

### Frontend Issues

- **API connection failed**: 
  - Check that backend is running on port 5000
  - Verify `REACT_APP_API_URL` in frontend `.env` file
  - Check browser console for CORS errors

- **Build errors**: 
  - Delete `node_modules` and `package-lock.json`
  - Run `npm install` again

### Gemini API Issues

- **API key not working**: 
  - Verify the key is correct in `.env`
  - Check API quota at Google AI Studio
  - The app will still work but without AI features

### Weather API Issues

- **Weather not loading**: 
  - Weather API is optional
  - Check browser location permissions
  - Verify API key if using OpenWeatherMap

## Production Deployment

### Backend
- Use a production WSGI server like Gunicorn:
  ```bash
  pip install gunicorn
  gunicorn -w 4 -b 0.0.0.0:5000 app:app
  ```

### Frontend
- Build for production:
  ```bash
  cd frontend
  npm run build
  ```
- Serve the `build` folder with a web server like Nginx or serve it with the Flask app

## Notes

- The model file (`plant_disease_model.h5`) is large and should be included in your deployment
- Make sure to keep your `.env` files secure and never commit them to version control
- For production, use environment variables instead of `.env` files

