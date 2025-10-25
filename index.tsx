import React, { useState, useEffect, useRef } from 'react';
import ReactDOM from 'react-dom/client';
import { GoogleGenAI } from "@google/genai";
import { ObjectDetector, FilesetResolver } from "@mediapipe/tasks-vision";

// --- ICONS ---
const ChatIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" /></svg>
);
const CloseIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" /></svg>
);
const SendIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8" /></svg>
);
const CameraIcon = ({className = "h-5 w-5 mr-2"}) => (
    <svg xmlns="http://www.w3.org/2000/svg" className={className} viewBox="0 0 20 20" fill="currentColor"><path fillRule="evenodd" d="M4 3a2 2 0 00-2 2v10a2 2 0 002 2h12a2 2 0 002-2V5a2 2 0 00-2-2H4zm12 12H4l4-8 3 6 2-4 3 6z" clipRule="evenodd" /><path d="M10 9a2.5 2.5 0 100-5 2.5 2.5 0 000 5z" /></svg>
);
const RefreshIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h5M20 20v-5h-5M4 4l1.5 1.5A9 9 0 0120.5 15M20 20l-1.5-1.5A9 9 0 003.5 9" /></svg>
);


// --- Capacity Gauge Component ---
const CapacityGauge = ({ count, max }) => {
    const radius = 80;
    const stroke = 12;
    const normalizedRadius = radius - stroke / 2;
    const circumference = normalizedRadius * 2 * Math.PI;
    const offset = circumference - (count / max) * circumference;

    let colorClass = 'gauge-info';
    if (count > max * 0.75) {
        colorClass = 'gauge-danger';
    } else if (count > max * 0.5) {
        colorClass = 'gauge-warning';
    }

    return (
        <div className="relative flex items-center justify-center w-[160px] h-[160px]">
            <svg height={radius * 2} width={radius * 2} className="-rotate-90">
                <circle className="gauge-bg" strokeWidth={stroke} r={normalizedRadius} cx={radius} cy={radius} />
                <circle
                    className={`gauge-fg ${colorClass}`}
                    strokeWidth={stroke}
                    strokeDasharray={`${circumference} ${circumference}`}
                    style={{ strokeDashoffset: offset }}
                    r={normalizedRadius}
                    cx={radius}
                    cy={radius}
                />
            </svg>
            <div className="absolute flex flex-col items-center justify-center">
                <span className={`text-5xl font-bold headcount-text ${colorClass}`}>{count}</span>
            </div>
        </div>
    );
};


// --- App Component ---
const App = () => {
    const [appState, setAppState] = useState('landing'); // 'landing' | 'app'
    const [isChatOpen, setIsChatOpen] = useState(false);
    const [messages, setMessages] = useState([]);
    const [userInput, setUserInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [crowdCount, setCrowdCount] = useState(0);
    const [isCameraOn, setIsCameraOn] = useState(false);
    const [videoDevices, setVideoDevices] = useState([]);
    const [selectedDeviceId, setSelectedDeviceId] = useState('');

    const videoRef = useRef(null);
    const detectorRef = useRef(null);
    const animationFrameId = useRef(null);
    const chatEndRef = useRef(null);

    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

    // --- Effects ---
    useEffect(() => {
        const initialize = async () => {
            await initMediaPipe();
            await getVideoDevices();
        };
        initialize();
    }, []);
    
    useEffect(() => {
        if (appState === 'app') {
            getVideoDevices();
        } else {
            stopWebcamStream();
        }
    }, [appState]);

    useEffect(() => {
        if (isCameraOn && selectedDeviceId) {
            startWebcamStream(selectedDeviceId);
        }
    }, [selectedDeviceId]);

    useEffect(() => {
        if (isChatOpen && messages.length === 0) {
            addBotMessage("Hello! I'm the CrowdSense AI. I'm ready to analyze the view. Ask me about crowd density, safety, or potential risks.");
        }
    }, [isChatOpen]);
    
    useEffect(() => {
        chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);
    
    useEffect(() => {
        const videoElement = videoRef.current;
        if (isCameraOn && videoElement) {
            const handleCanPlay = () => predictVideo();
            videoElement.addEventListener('loadeddata', handleCanPlay);
            return () => {
                videoElement.removeEventListener('loadeddata', handleCanPlay);
                stopPredictionLoop();
            };
        } else {
            stopPredictionLoop();
        }
    }, [isCameraOn]);


    // --- Core Functions ---
    const initMediaPipe = async () => {
        try {
            const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/wasm");
            const detector = await ObjectDetector.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: `https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite`,
                    delegate: "GPU",
                },
                scoreThreshold: 0.5,
                runningMode: "VIDEO",
                categoryAllowlist: ["person"],
            });
            detectorRef.current = detector;
        } catch (error) {
            console.error("Error initializing MediaPipe:", error);
            if (isChatOpen) addBotMessage("Sorry, there was an error loading the vision model.");
        }
    };

    const getVideoDevices = async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
            console.warn("enumerateDevices() not supported.");
            return;
        }
        try {
            await navigator.mediaDevices.getUserMedia({video: true}); // Request permission
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoInputs = devices.filter(device => device.kind === 'videoinput');
            setVideoDevices(videoInputs);
            if (videoInputs.length > 0) {
                if (!selectedDeviceId || !videoInputs.find(d => d.deviceId === selectedDeviceId)) {
                   setSelectedDeviceId(videoInputs[0].deviceId);
                }
            } else {
                setSelectedDeviceId('');
            }
        } catch (err) {
            console.error(`${err.name}: ${err.message}`);
        }
    };

    const stopPredictionLoop = () => {
        if (animationFrameId.current) {
            cancelAnimationFrame(animationFrameId.current);
            animationFrameId.current = null;
        }
    };

    const stopWebcamStream = () => {
        stopPredictionLoop();
        if (videoRef.current && videoRef.current.srcObject) {
            videoRef.current.srcObject.getTracks().forEach(track => track.stop());
            videoRef.current.srcObject = null;
        }
        setCrowdCount(0);
        setIsCameraOn(false);
    };

    const startWebcamStream = async (deviceId) => {
        stopWebcamStream(); // Ensure any existing stream is stopped
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && deviceId) {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: { deviceId: { exact: deviceId }, width: 1280, height: 720 }
                });
                videoRef.current.srcObject = stream;
                setIsCameraOn(true);
            } catch (error) {
                console.error("Error accessing webcam:", error);
                if (isChatOpen) addBotMessage("Could not access the camera. Please grant permission and try again.");
                setIsCameraOn(false);
            }
        }
    };
    
    const toggleCamera = async () => {
        if (isCameraOn) {
            stopWebcamStream();
        } else if (selectedDeviceId) {
            await startWebcamStream(selectedDeviceId);
        }
    };
    
    const handleDeviceChange = (e) => {
        setSelectedDeviceId(e.target.value);
    };

    const predictVideo = () => {
        if (!detectorRef.current || !videoRef.current || !isCameraOn) {
            stopPredictionLoop();
            return;
        }
        const detections = detectorRef.current.detectForVideo(videoRef.current, performance.now());
        setCrowdCount(detections?.detections?.length || 0);
        animationFrameId.current = requestAnimationFrame(predictVideo);
    };

    // --- Chat Functions ---
    const addBotMessage = (text) => {
        setMessages(prev => [...prev.filter(m => m.id !== 'thinking'), { id: Date.now(), text, sender: 'bot' }]);
    };
    
    const handleSendMessage = async (e) => {
        e.preventDefault();
        if (!userInput.trim() || isLoading) return;

        const userMessage = { id: Date.now(), text: userInput, sender: 'user' };
        setMessages(prev => [...prev, userMessage, { id: 'thinking', text: 'Thinking...', sender: 'bot' }]);
        setUserInput('');
        setIsLoading(true);

        try {
            const systemInstruction = `You are CrowdSense AI, a sophisticated crowd safety and management assistant. Your primary goal is to analyze crowd data and provide actionable safety advice.
            **Safety Principles:**
            - **Low Density (Safe):** 1-2 people per square meter.
            - **Moderate Density (Caution):** 3 people per square meter.
            - **High Density (Dangerous):** 4 people per square meter. Risk of crowd crush begins.
            - **Critical Density (Extreme Danger):** 5+ people per square meter. High probability of stampede and fatalities.
            **Your Task:**
            When a user asks a question, use the provided live headcount and assume the camera is viewing an area of approximately 25 square meters. Calculate the crowd density (headcount / 25). Based on this density, assess the situation using the safety principles. Provide a clear, concise, and helpful response. If the situation is dangerous or critical, state the risk level, explain why, and calculate the number of people that need to be relocated to bring the density down to a safe level of 2 people per square meter. Respond in clear, well-formatted markdown.`;

            const contents = `The current estimated headcount is ${crowdCount}. The user's question is: "${userInput}". Analyze and respond according to your instructions.`;
            
            const response = await ai.models.generateContent({
                model: 'gemini-2.5-flash',
                contents: contents,
                config: { systemInstruction }
            });

            addBotMessage(response.text);
        } catch (error) {
            console.error("Error calling Gemini API:", error);
            addBotMessage("Sorry, I'm having trouble connecting to my brain right now. Please try again.");
        } finally {
            setIsLoading(false);
        }
    };
    
    // --- Render Logic ---
    if (appState === 'landing') {
        return (
            <div className="min-h-screen flex flex-col items-center justify-center text-center p-4">
                <header className="relative z-10">
                    <h1 className="text-5xl md:text-7xl font-bold text-white tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-sky-400 to-blue-500">CrowdSense</h1>
                    <p className="text-lg text-slate-300 mt-4 max-w-xl">AI-Powered Crowd Intelligence. Count crowds, analyze density, and ensure safety in real-time.</p>
                    <button onClick={() => setAppState('app')} className="mt-8 px-8 py-3 text-lg font-semibold text-white rounded-full btn-primary focus:outline-none focus:ring-4 focus:ring-blue-500/50">
                        Launch Dashboard
                    </button>
                </header>
            </div>
        );
    }

    return (
        <div className="min-h-screen flex flex-col items-center p-4 sm:p-6 lg:p-8">
            <header className="w-full max-w-6xl mb-6">
                <h1 className="text-3xl font-bold text-white">CrowdSense Dashboard</h1>
                <p className="text-slate-400">Real-time crowd monitoring and safety analysis.</p>
            </header>
            
            <main className="main-grid w-full max-w-6xl">
                {/* Media Viewer */}
                <div className="bg-glass rounded-xl p-4 flex flex-col items-center justify-center min-h-[300px] lg:min-h-[500px] overflow-hidden">
                    {!isCameraOn && (
                        <div className="text-center text-slate-400 flex flex-col items-center">
                           <CameraIcon className="w-16 h-16" />
                           <p className="mt-2 font-semibold text-lg text-slate-300">Camera is Off</p>
                           <p className="text-sm">Use the control panel to activate the live stream.</p>
                        </div>
                    )}
                    <video ref={videoRef} autoPlay playsInline muted className={`w-full h-auto rounded-lg transition-opacity duration-300 ${isCameraOn ? 'block opacity-100' : 'hidden opacity-0'}`}></video>
                </div>

                {/* Controls & Data */}
                <aside className="bg-glass rounded-xl p-4 flex flex-col gap-6">
                    <div>
                        <h2 className="text-lg font-semibold mb-3 text-slate-200">Camera Source</h2>
                        <div className="flex items-center gap-2">
                            <select
                                value={selectedDeviceId}
                                onChange={handleDeviceChange}
                                disabled={isCameraOn}
                                className="w-full custom-select disabled:opacity-50 disabled:cursor-not-allowed"
                            >
                                {videoDevices.length > 0 ? (
                                    videoDevices.map((device) => (
                                        <option key={device.deviceId} value={device.deviceId}>
                                            {device.label || `Camera ${videoDevices.indexOf(device) + 1}`}
                                        </option>
                                    ))
                                ) : (
                                    <option value="">No cameras found</option>
                                )}
                            </select>
                            <button onClick={getVideoDevices} disabled={isCameraOn} className="p-2.5 rounded-lg bg-slate-700 hover:bg-slate-600 disabled:opacity-50 disabled:cursor-not-allowed transition-colors" aria-label="Refresh camera list">
                                <RefreshIcon />
                            </button>
                        </div>
                        {!isCameraOn && (
                            <p className="text-xs text-slate-400 mt-2">
                                Connect an external camera, then click the refresh button if it doesn't appear in the list.
                            </p>
                        )}
                    </div>

                    <div className="space-y-4 border-t border-slate-700 pt-4">
                        <button
                            onClick={toggleCamera}
                            disabled={!selectedDeviceId && !isCameraOn}
                            className={`w-full py-2.5 px-4 rounded-lg font-semibold transition-all duration-300 focus:outline-none focus:ring-4 disabled:opacity-50 disabled:cursor-not-allowed ${
                                isCameraOn 
                                ? 'btn-danger focus:ring-rose-500/50' 
                                : 'btn-primary focus:ring-blue-500/50'
                            }`}
                        >
                            {isCameraOn ? 'Stop Stream' : 'Start Stream'}
                        </button>
                    </div>
                    
                    <div className="flex-grow flex flex-col justify-center items-center border-t border-slate-700 pt-4">
                        <h2 className="text-lg font-semibold text-slate-300 mb-4">Estimated Headcount</h2>
                        <CapacityGauge count={crowdCount} max={100} />
                    </div>
                </aside>
            </main>

            {/* Chat Widget */}
            <div className={`fixed bottom-0 right-0 m-4 sm:m-6 md:m-8 chat-widget z-50 ${isChatOpen ? 'transform-none opacity-100' : 'transform translate-y-16 opacity-0 pointer-events-none'}`}>
                 <div className="w-80 sm:w-96 h-[500px] border border-slate-600 rounded-lg shadow-2xl flex flex-col bg-glass">
                    <header className="bg-slate-900/30 p-3 rounded-t-lg flex justify-between items-center">
                        <h2 className="text-lg font-semibold">CrowdSense AI</h2>
                        <button onClick={() => setIsChatOpen(false)} className="text-slate-300 hover:text-white"><CloseIcon /></button>
                    </header>
                    <main className="flex-1 p-3 overflow-y-auto">
                        <div className="flex flex-col space-y-3">
                            {messages.map((msg) => (
                                <div key={msg.id} className={`flex ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}>
                                    <div className={`px-4 py-2 rounded-lg chat-bubble ${msg.sender === 'user' ? 'bg-blue-600' : 'bg-slate-600'}`}>
                                        {msg.id === 'thinking' ? (
                                             <div className="flex items-center space-x-2"><div className="loader"></div><span className="text-sm">Thinking...</span></div>
                                        ) : (
                                            <p className="text-sm" dangerouslySetInnerHTML={{ __html: msg.text.replace(/\n/g, '<br />') }}></p>
                                        )}
                                    </div>
                                </div>
                            ))}
                             <div ref={chatEndRef} />
                        </div>
                    </main>
                    <footer className="p-3 border-t border-slate-700/50">
                        <form onSubmit={handleSendMessage} className="flex items-center space-x-2">
                            <input
                                type="text"
                                value={userInput}
                                onChange={(e) => setUserInput(e.target.value)}
                                placeholder="Is this crowd safe?"
                                className="flex-1 bg-slate-700/50 border border-slate-600 rounded-full px-4 py-2 text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500"
                                disabled={isLoading}
                            />
                            <button type="submit" className="bg-blue-600 hover:bg-blue-500 p-2.5 rounded-full text-white disabled:opacity-50 transition-colors" disabled={isLoading || !userInput.trim()}><SendIcon /></button>
                        </form>
                    </footer>
                </div>
            </div>

            {/* Chat Toggle Button */}
            <button
                onClick={() => setIsChatOpen(true)}
                className={`fixed bottom-8 right-8 p-4 rounded-full shadow-lg hover:scale-110 transform transition-all duration-200 z-40 ${isChatOpen ? 'scale-0' : 'scale-100'} btn-primary`}
                aria-label="Open Chat"
            >
                <ChatIcon />
            </button>
        </div>
    );
};

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);