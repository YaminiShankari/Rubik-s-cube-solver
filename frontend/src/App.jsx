import React, { useState, useRef, useEffect } from 'react';
import { Camera, RotateCw, CheckCircle, AlertCircle, Play, XCircle } from 'lucide-react';

// Replace this with your actual image import
import cubeImage from '../src/assets/pic1.jpg';

const FACE_ORDER = [
  { color: 'white', name: 'White', instruction: 'Place the WHITE centered face' },
  { color: 'orange', name: 'Orange', instruction: 'Now show the ORANGE centered face' },
  { color: 'yellow', name: 'Yellow', instruction: 'Now show the YELLOW centered face' },
  { color: 'red', name: 'Red', instruction: 'Now show the RED centered face' },
  { color: 'blue', name: 'Blue', instruction: 'Now show the BLUE centered face' },
  { color: 'green', name: 'Green', instruction: 'Now show the GREEN centered face' }
];

const COLOR_MAP = {
  white: '#FFFFFF',
  orange: '#FF8C00',
  yellow: '#FFD700',
  red: '#FF0000',
  blue: '#0000FF',
  green: '#00FF00'
};

const RubiksCubeSolver = () => {
  const [stage, setStage] = useState('home');
  const [currentFaceIndex, setCurrentFaceIndex] = useState(0);
  const [capturedFaces, setCapturedFaces] = useState({});
  const [currentPrediction, setCurrentPrediction] = useState(null);
  const [solution, setSolution] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [stream, setStream] = useState(null);
  const [awaitingConfirmation, setAwaitingConfirmation] = useState(false);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  useEffect(() => {
    if (stage === 'capture' && !stream) {
      startCamera();
    }
    return () => {
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [stage]);

  // Ensure video stream is connected when awaitingConfirmation changes
  useEffect(() => {
    if (videoRef.current && stream && !awaitingConfirmation) {
      videoRef.current.srcObject = stream;
    }
  }, [awaitingConfirmation, stream]);

  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 640, height: 480 } 
      });
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
      }
    } catch (err) {
      setError('Camera access denied. Please allow camera access.');
    }
  };

  const captureFrame = async () => {
    if (!videoRef.current || !canvasRef.current) return;
    
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    // Flip the image horizontally (mirror effect)
    ctx.save();
    ctx.scale(-1, 1);
    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
    ctx.restore();
    
    const imageData = canvas.toDataURL('image/jpeg');
    const currentFace = FACE_ORDER[currentFaceIndex];
    
    setLoading(true);
    setError('');
    
    try {
      const response = await fetch('http://localhost:5000/api/capture-face', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          faceColor: currentFace.color,
          image: imageData
        })
      });
      
      const data = await response.json();
      
      if (data.success) {
        setCurrentPrediction(data.predicted);
        setAwaitingConfirmation(true);
      } else {
        setError(data.error || 'Failed to capture face');
      }
    } catch (err) {
      setError('Failed to connect to server. Is it running?');
    } finally {
      setLoading(false);
    }
  };

  const confirmFace = async () => {
    const currentFace = FACE_ORDER[currentFaceIndex];
    setLoading(true);
    setError('');
    
    try {
      const response = await fetch('http://localhost:5000/api/confirm-face', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          faceColor: currentFace.color
        })
      });
      
      const data = await response.json();
      
      if (data.success) {
        setCapturedFaces(prev => ({
          ...prev,
          [currentFace.color]: currentPrediction
        }));
        
        setCurrentPrediction(null);
        setAwaitingConfirmation(false);
        
        if (currentFaceIndex < FACE_ORDER.length - 1) {
          setCurrentFaceIndex(prev => prev + 1);
        } else {
          solveCube();
        }
      } else {
        setError(data.error || 'Failed to confirm face');
      }
    } catch (err) {
      setError('Failed to connect to server.');
    } finally {
      setLoading(false);
    }
  };

  const retakeFace = async () => {
    const currentFace = FACE_ORDER[currentFaceIndex];
    
    try {
      await fetch('http://localhost:5000/api/retake-face', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          faceColor: currentFace.color
        })
      });
    } catch (err) {
      console.error('Retake request failed:', err);
    }
    
    setCurrentPrediction(null);
    setAwaitingConfirmation(false);
    setError('');
  };

  const solveCube = async () => {
    setLoading(true);
    setError('');
    
    try {
      const response = await fetch('http://localhost:5000/api/solve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });
      
      const data = await response.json();
      
      if (data.success) {
        setSolution(data);
        setStage('solution');
        if (stream) {
          stream.getTracks().forEach(track => track.stop());
          setStream(null);
        }
      } else {
        setError(data.error || 'Failed to solve cube');
      }
    } catch (err) {
      setError('Failed to solve cube: ' + err.message);
    } finally {
      setLoading(false);
    }
  };

  const resetApp = async () => {
    await fetch('http://localhost:5000/api/reset', { method: 'POST' }).catch(() => {});
    setCapturedFaces({});
    setSolution(null);
    setCurrentFaceIndex(0);
    setCurrentPrediction(null);
    setAwaitingConfirmation(false);
    setError('');
    setStage('home');
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
  };

  const startCapture = () => {
    setStage('capture');
    setCapturedFaces({});
    setCurrentFaceIndex(0);
    setCurrentPrediction(null);
    setAwaitingConfirmation(false);
    setError('');
  };

  if (stage === 'home') {
    return (
      <div className="min-h-screen bg-gradient-to-br from-blue-50 to-purple-50 p-4 md:p-8 overflow-x-hidden">
        <div className="max-w-6xl mx-auto w-full">
          <h1 className="text-3xl sm:text-4xl md:text-5xl font-bold text-center mb-4 text-gray-800">
            🧩 Rubik's Cube Solver
          </h1>
          <p className="text-center text-gray-600 mb-8 md:mb-12">
            AI-Powered Solution with Auto-Calibration
          </p>
          
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 md:gap-8 items-center">
            <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8 flex items-center justify-center min-h-[300px] w-full">
              <div className="text-center w-full">
                <img 
                  src={cubeImage} 
                  alt="Rubik's Cube" 
                  className="w-full max-w-sm mx-auto mb-4 rounded-lg"
                  onError={(e) => {
                    e.target.style.display = 'none';
                  }}
                />
              </div>
            </div>
            
            <div className="space-y-4 md:space-y-6 w-full">
              <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8">
                <h2 className="text-xl md:text-2xl font-bold mb-4 text-gray-800">
                  How it works
                </h2>

                <div className="space-y-4">
                  <div className="flex items-start gap-3">
                    <div className="bg-blue-100 rounded-full p-2 mt-1 flex-shrink-0">
                      <Camera className="w-5 h-5 text-blue-600" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <h3 className="font-semibold text-gray-800">Step 1: Capture</h3>
                      <p className="text-gray-600 text-sm">
                        Show each face of your cube to the camera (6 faces total)
                      </p>
                    </div>
                  </div>
                  
                  <div className="flex items-start gap-3">
                    <div className="bg-purple-100 rounded-full p-2 mt-1 flex-shrink-0">
                      <CheckCircle className="w-5 h-5 text-purple-600" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <h3 className="font-semibold text-gray-800">Step 2: Verify</h3>
                      <p className="text-gray-600 text-sm">
                        Confirm detected colors before moving to next face
                      </p>
                    </div>
                  </div>
                  
                  <div className="flex items-start gap-3">
                    <div className="bg-green-100 rounded-full p-2 mt-1 flex-shrink-0">
                      <RotateCw className="w-5 h-5 text-green-600" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <h3 className="font-semibold text-gray-800">Step 3: Solve</h3>
                      <p className="text-gray-600 text-sm">
                        Get step-by-step instructions to solve your cube
                      </p>
                    </div>
                  </div>
                </div>
              </div>
              
              <button
                onClick={startCapture}
                className="w-full bg-gradient-to-r from-blue-600 to-purple-600 text-white py-3 md:py-4 rounded-xl font-semibold text-base md:text-lg hover:from-blue-700 hover:to-purple-700 transition-all shadow-lg flex items-center justify-center gap-2"
              >
                <Play className="w-5 h-5 md:w-6 md:h-6" />
                Start Solving
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (stage === 'capture') {
    const currentFace = FACE_ORDER[currentFaceIndex];
    const progress = ((currentFaceIndex) / FACE_ORDER.length) * 100;

    return (
      <div className="min-h-screen bg-gradient-to-br from-blue-50 to-purple-50 p-4 md:p-8 overflow-x-hidden">
        <div className="max-w-4xl mx-auto w-full">
          <h1 className="text-2xl md:text-4xl font-bold text-center mb-6 md:mb-8 text-gray-800">
            Capture Cube Faces
          </h1>
          
          <div className="mb-6 md:mb-8">
            <div className="flex justify-between mb-2">
              <span className="text-sm font-medium text-gray-700">
                Face {currentFaceIndex + 1} of {FACE_ORDER.length}
              </span>
              <span className="text-sm font-medium text-gray-700">
                {Math.round(progress)}% Complete
              </span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-3">
              <div 
                className="bg-gradient-to-r from-blue-600 to-purple-600 h-3 rounded-full transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>

          <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
            <div className="flex items-center justify-between flex-wrap gap-4">
              <div className="flex-1 min-w-0">
                <h2 className="text-xl md:text-2xl font-bold text-gray-800 mb-2">
                  {currentFace.name} Face
                </h2>
                <p className="text-gray-600 text-sm md:text-base">{currentFace.instruction}</p>
              </div>
              <div 
                className="w-12 h-12 md:w-16 md:h-16 rounded-lg border-4 border-gray-300 flex-shrink-0"
                style={{ backgroundColor: currentFace.color }}
              />
            </div>
          </div>

          {!awaitingConfirmation && (
            <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
              <div className="relative aspect-video bg-gray-900 rounded-lg overflow-hidden">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  className="w-full h-full object-cover"
                  style={{ transform: 'scaleX(-1)' }}
                />
                
                <div className="absolute inset-0 flex items-center justify-center">
                  <div 
                    className="relative" 
                    style={{ 
                      width: '280px', 
                      height: '280px',
                      maxWidth: '70%',
                      maxHeight: '70%'
                    }}
                  >
                    <div className="absolute inset-0 border-4 border-white rounded-lg shadow-lg" />
                    <div className="absolute inset-0 grid grid-cols-3 grid-rows-3">
                      {[...Array(9)].map((_, i) => (
                        <div key={i} className="border border-white border-opacity-70" />
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {awaitingConfirmation && currentPrediction && (
            <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
              <h3 className="text-lg md:text-xl font-bold text-gray-800 mb-4">
                Verify Detected Colors
              </h3>
              <p className="text-gray-600 mb-4 text-sm md:text-base">
                Please confirm if these colors match your cube's {currentFace.name.toLowerCase()} face:
              </p>
              
              <div className="flex justify-center mb-6">
                <div className="inline-grid grid-cols-3 gap-2 p-4 bg-gray-100 rounded-lg">
                  {currentPrediction.map((row, rowIdx) => (
                    row.map((color, colIdx) => (
                      <div
                        key={`${rowIdx}-${colIdx}`}
                        className="w-12 h-12 md:w-16 md:h-16 rounded-lg border-2 border-gray-400 shadow-md"
                        style={{ backgroundColor: COLOR_MAP[color] || '#808080' }}
                        title={color}
                      />
                    ))
                  ))}
                </div>
              </div>

              <div className="flex gap-3">
                <button
                  onClick={confirmFace}
                  disabled={loading}
                  className="flex-1 bg-gradient-to-r from-green-600 to-green-700 text-white py-3 md:py-4 rounded-xl font-semibold text-sm md:text-base hover:from-green-700 hover:to-green-800 transition-all shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                >
                  <CheckCircle className="w-5 h-5" />
                  {loading ? 'Confirming...' : 'Confirm & Continue'}
                </button>
                
                <button
                  onClick={retakeFace}
                  disabled={loading}
                  className="flex-1 bg-gradient-to-r from-red-600 to-red-700 text-white py-3 md:py-4 rounded-xl font-semibold text-sm md:text-base hover:from-red-700 hover:to-red-800 transition-all shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                >
                  <XCircle className="w-5 h-5" />
                  Retake Photo
                </button>
              </div>
            </div>
          )}

          <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
            <h3 className="font-semibold text-gray-800 mb-3 text-sm md:text-base">Captured Faces:</h3>
            <div className="flex gap-2 md:gap-3 flex-wrap">
              {FACE_ORDER.map((face, idx) => (
                <div
                  key={face.color}
                  className={`px-3 md:px-4 py-2 rounded-lg font-medium text-sm ${
                    capturedFaces[face.color]
                      ? 'bg-green-100 text-green-800'
                      : idx === currentFaceIndex
                      ? 'bg-blue-100 text-blue-800'
                      : 'bg-gray-100 text-gray-500'
                  }`}
                >
                  {capturedFaces[face.color] ? '✓' : idx === currentFaceIndex ? '◯' : '○'} {face.name}
                </div>
              ))}
            </div>
          </div>

          {error && (
            <div className="bg-red-50 border border-red-200 rounded-xl p-4 mb-4 md:mb-6 flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-red-600 mt-0.5 flex-shrink-0" />
              <p className="text-red-800 text-sm md:text-base">{error}</p>
            </div>
          )}

          {!awaitingConfirmation && (
            <div className="flex gap-3 md:gap-4">
              <button
                onClick={captureFrame}
                disabled={loading}
                className="flex-1 bg-gradient-to-r from-blue-600 to-purple-600 text-white py-3 md:py-4 rounded-xl font-semibold text-sm md:text-lg hover:from-blue-700 hover:to-purple-700 transition-all shadow-lg disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {loading ? 'Processing...' : 'Capture Face'}
              </button>
              
              <button
                onClick={resetApp}
                className="px-4 md:px-6 py-3 md:py-4 bg-gray-200 text-gray-700 rounded-xl font-semibold text-sm md:text-base hover:bg-gray-300 transition-all"
              >
                Cancel
              </button>
            </div>
          )}

          <canvas ref={canvasRef} className="hidden" />
        </div>
      </div>
    );
  }

  if (stage === 'solution' && solution) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-blue-50 to-purple-50 p-4 md:p-8 overflow-x-hidden">
        <div className="max-w-4xl mx-auto w-full">
          <h1 className="text-2xl md:text-4xl font-bold text-center mb-4 text-gray-800">
            ✅ Solution Found!
          </h1>
          <p className="text-center text-gray-600 mb-6 md:mb-8 text-sm md:text-base">
            Follow these steps to solve your Rubik's Cube
          </p>

          <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
            <div className="grid grid-cols-2 gap-4 text-center">
              <div>
                <p className="text-gray-600 text-xs md:text-sm mb-1">Total Moves</p>
                <p className="text-2xl md:text-4xl font-bold text-blue-600">{solution.totalMoves}</p>
              </div>
              <div>
                <p className="text-gray-600 text-xs md:text-sm mb-1">Move Sequence</p>
                <p className="text-sm md:text-lg font-mono text-gray-800 break-all">{solution.solution}</p>
              </div>
            </div>
          </div>

          <div className="bg-gradient-to-r from-yellow-50 to-orange-50 border-2 border-orange-200 rounded-xl p-4 md:p-6 mb-4 md:mb-6">
            <h3 className="font-bold text-gray-800 mb-3 text-base md:text-lg">🎯 Important: Cube Orientation</h3>
            <p className="text-gray-700 mb-3 text-sm md:text-base">Hold your cube with:</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs md:text-sm">
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-white border-2 border-gray-300 flex-shrink-0" />
                <span>WHITE on top (U)</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-yellow-400 border-2 border-gray-300 flex-shrink-0" />
                <span>YELLOW on bottom (D)</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-green-500 border-2 border-gray-300 flex-shrink-0" />
                <span>GREEN facing you (F)</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-blue-500 border-2 border-gray-300 flex-shrink-0" />
                <span>BLUE away from you (B)</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-red-500 border-2 border-gray-300 flex-shrink-0" />
                <span>RED on right (R)</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-4 h-4 rounded bg-orange-500 border-2 border-gray-300 flex-shrink-0" />
                <span>ORANGE on left (L)</span>
              </div>
            </div>
          </div>

          <div className="bg-white rounded-xl shadow-lg p-4 md:p-6 mb-4 md:mb-6">
            <h3 className="font-bold text-gray-800 mb-4 text-lg md:text-xl">Step-by-Step Instructions</h3>
            <div className="space-y-3 max-h-96 overflow-y-auto">
              {solution.steps.map((step, idx) => (
                <div key={idx} className="flex items-start gap-3 md:gap-4 p-3 bg-gray-50 rounded-lg hover:bg-blue-50 transition-colors">
                  <div className="bg-blue-600 text-white rounded-full w-7 h-7 md:w-8 md:h-8 flex items-center justify-center font-bold flex-shrink-0 text-sm md:text-base">
                    {idx + 1}
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="font-mono text-base md:text-lg font-bold text-gray-800 mb-1">{step.move}</p>
                    <p className="text-gray-600 text-xs md:text-sm">{step.description}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <button
            onClick={resetApp}
            className="w-full bg-gradient-to-r from-green-600 to-blue-600 text-white py-3 md:py-4 rounded-xl font-semibold text-base md:text-lg hover:from-green-700 hover:to-blue-700 transition-all shadow-lg"
          >
            Solve Another Cube
          </button>
        </div>
      </div>
    );
  }

  return null;
};

export default RubiksCubeSolver;